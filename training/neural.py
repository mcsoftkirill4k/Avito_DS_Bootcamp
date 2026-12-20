from .common import *
from baseline import candidates, number, best, verts
import re, os

folder = OUT


def options(d, seller=False):
    for j, l, r, p in candidates(d):
        yield j, l, r, p
        s = d[j]["text"]
        if p.lower().endswith("тыс") and s[r : r + 1] == ".":
            yield j, l, r + 1, p + "."
        m = re.match(number, p)
        if m and m.end() < len(p):
            yield j, l, l + m.end(), m[0]
    if seller:
        for j, m in enumerate(d[:-1]):
            if (
                m["side"]
                and not d[j + 1]["side"]
                and re.search(
                    r"\b(беру|договорились|согласен|ок|заберу|устраивает)\b",
                    d[j + 1]["text"],
                    re.I,
                )
            ):
                for _, l, r, p in candidates([dict(side=False, text=m["text"])]):
                    yield j, l, r, p


def templates():
    for k in range(1, 7):
        with open(f"runs/synthetic/part{k}.csv", encoding="utf8") as f:
            for a in csv.DictReader(f):
                yield a["chat_id"], a["vertical"], json.loads(a["payload"]), a["target"]


def neural(phase):
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )

    torch.manual_seed(741)
    llm = OUT.name == "qwen"
    if llm:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        name = "Qwen/Qwen3-4B"
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "right"
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=quant,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if phase > 1:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model, folder / f"epoch{phase - 1}", is_trainable=True
            )
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                ),
            )
        model.print_trainable_parameters()
    else:
        name = "deepvk/RuModernBERT-base"
        tok = AutoTokenizer.from_pretrained(name, revision="patched-tokenizer")
        model = AutoModelForSequenceClassification.from_pretrained(
            name, revision="patched-tokenizer", num_labels=2
        ).cuda()
        tok.add_special_tokens(
            {"additional_special_tokens": ["[CAND]", "[/CAND]", "[OTHER_NUM]"]}
        )
        model.resize_token_embeddings(len(tok))
    samples = []
    ev = []
    ids = []
    prices = []
    for training, ds in [(True, training_set(phase) if llm else fit), (False, rows)]:
        for i, (_, v, d, t) in enumerate(ds):
            opts = list(options(d))
            if training and t != "NONE" and not any(o[3] == t for o in opts):
                continue
            if not opts:
                continue
            if llm:
                choices = ["NONE"] + list(dict.fromkeys(o[3] for o in opts))
                turns = [("П: " if not m["side"] else "Пр: ") + m["text"] for m in d]
                suffix = (
                    "\nЦена покупателя, максимальная из предложенных. Верни номер. "
                    + str(list(enumerate(choices)))
                    + "\nНомер:"
                )
                tail = tok.encode(suffix, add_special_tokens=False)
                if len(tail) > 460:
                    continue
                prefix = tok.encode(
                    v + " П покупатель, Пр продавец.\n", add_special_tokens=False
                )
                context = tok.encode("\n".join(turns), add_special_tokens=False)
                prompt = prefix + context[-(505 - len(prefix) - len(tail)) :] + tail
                if training:
                    answer = tok.encode(
                        str(choices.index(t)), add_special_tokens=False
                    ) + [tok.eos_token_id]
                    samples.extend(
                        [(prompt + answer, [-100] * len(prompt) + answer)]
                        * (3 if v in ("Realty", "Services") else 1)
                    )
                else:
                    ev.append((prompt, choices, i))
            else:
                for j, l, r, p in opts:

                    def mask(s):
                        return re.sub(number, "[OTHER_NUM]", s)

                    s = d[j]["text"]
                    marked = (
                        mask(s[max(l - 130, 0) : l])
                        + " [CAND] "
                        + p
                        + " [/CAND] "
                        + mask(s[r : r + 130])
                    )
                    context = " ".join(
                        ("Продавец " if m["side"] else "Покупатель ")
                        + mask(m["text"][:160])
                        for k, m in enumerate(d)
                        if abs(k - j) <= 2 and k != j
                    )
                    seq = tok.encode(
                        v + " " + marked, context, truncation=True, max_length=384
                    )
                    if training:
                        samples.append((seq, int(p == t)))
                    else:
                        ev.append(seq)
                        ids.append(i)
                        prices.append(p)
    print("samples", len(samples), "eval", len(ev))
    bs = int(os.getenv("MICRO", "2")) if llm else 4
    assert bs in (1, 2, 4, 8, 16)
    accum = 16 // bs
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=[0, 1e-4, 5e-5, 3e-5][phase] if llm else 2e-5,
    )

    def batch(seq):
        return tok.pad([dict(input_ids=a) for a in seq], return_tensors="pt").to("cuda")

    for epoch in range(phase - 1, phase) if llm else range(2):
        model.train()
        order = np.random.default_rng(42 + epoch).permutation(len(samples))
        for j in range(0, len(order), bs):
            seq, labels = zip(*(samples[k] for k in order[j : j + bs]))
            data = batch(seq)
            if llm:
                labels = [
                    a + [-100] * (data.input_ids.shape[1] - len(a)) for a in labels
                ]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**data, labels=torch.tensor(labels, device="cuda")).loss
            (loss / accum).backward()
            if (j // bs + 1) % accum == 0 or j + bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if j % 200 == 0:
                print(
                    epoch,
                    j,
                    len(order),
                    loss.item(),
                    torch.cuda.max_memory_reserved() / 2**30,
                )

        model.save_pretrained(folder / f"epoch{epoch + 1}")
        tok.save_pretrained(folder / f"epoch{epoch + 1}")
        if llm and phase < 3:
            return
        if not llm and epoch == 0:
            continue
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if llm:
                ans = np.full(len(rows), "NONE", object)
                for prompt, choices, i in ev:
                    out = model.generate(
                        **batch([prompt]),
                        max_new_tokens=5,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
                    reply = tok.decode(
                        out[0, len(prompt) :], skip_special_tokens=True
                    ).strip()
                    if reply.isdecimal() and int(reply) < len(choices):
                        ans[i] = choices[int(reply)]
                report((ans != "NONE").astype(float), ans, {v: 0.5 for v in verts})
            else:
                scores = []
                for j in range(0, len(ev), 8):
                    scores.extend(
                        model(**batch(ev[j : j + 8]))
                        .logits.float()
                        .softmax(1)[:, 1]
                        .tolist()
                    )
                report(*best(rows, scores, ids, prices))


def training_set(phase):
    from sklearn.model_selection import StratifiedGroupKFold

    if phase == 1:
        return fit + list(templates())
    strata = [v + str(t != "NONE") for _, v, _, t in fit]
    groups = [k for k, *_ in fit]
    used, unused = next(
        StratifiedGroupKFold(2, shuffle=True, random_state=42).split(
            fit, strata, groups
        )
    )
    if phase == 2:
        return [fit[i] for i in used]
    target_count = round(0.4 * (len(fit) + len(held)))
    _, retained = next(
        StratifiedGroupKFold(5, shuffle=True, random_state=166).split(
            unused, [strata[i] for i in unused], [groups[i] for i in unused]
        )
    )
    retained_set = set(retained)
    ordered = list(unused[retained]) + [
        i for j, i in enumerate(unused) if j not in retained_set
    ]
    selected_ids = set()
    selected = []
    by_id = {}
    for i in unused:
        by_id.setdefault(groups[i], []).append(i)
    for i in ordered:
        k = groups[i]
        if k not in selected_ids:
            selected_ids.add(k)
            selected.extend(by_id[k])
            if len(selected) >= target_count:
                break
    assert not selected_ids.intersection(groups[i] for i in used)
    assert not selected_ids.intersection(k for k, *_ in held + val + test)
    real = [fit[i] for i in selected]
    synthetic = [
        json.loads(line)
        for line in (Path("runs/synthetic") / "train_balanced.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    assert len(synthetic) == 960
    synth_rows = [
        (r["chat_id"], r["vertical"], r["payload"], r["target"]) for r in synthetic
    ]
    print("Original", len(real), "Synthetic", len(synth_rows), flush=True)
    return real + synth_rows


if __name__ == "__main__":
    import sys

    neural(int(sys.argv[1]))
