"""Cross-fitted RuModernBERT candidate classifier and CatBoost reranker."""

import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from audit import read
from baseline import best, build, candidates, evaluate

MODEL = "deepvk/RuModernBERT-base"
REVISION = "patched-tokenizer"


def amount(text):
    """Approximate numeric feature for explicit scales and common digit formats."""
    match = re.match(r"^([0-9][0-9., \xa0\u202f]*)(.*)$", text.lower())
    if not match:
        return np.nan
    digits, unit = match.groups()
    digits = re.sub(r"\s", "", digits)
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", digits):
        digits = re.sub(r"[.,]", "", digits)
    digits = digits.replace(",", ".")
    if not re.fullmatch(r"\d+(?:\.\d+)?", digits) or len(digits) > 20:
        return np.nan
    scale = (
        1_000_000
        if re.match(r"млн|миллион|лям|мл$", unit)
        else (1000 if re.match(r"тыс|[кkт]", unit) else 1)
    )
    return float(Decimal(digits) * scale)


def prepare(data, tokenizer, max_length):
    _, numeric, y, ids, spans = build(data)
    prompts, extras = [], []
    for _, vertical, dialogue, _ in data:
        options = list(candidates(dialogue))
        values = [amount(option[3]) for option in options]
        duplicates = Counter(option[3] for option in options)
        for (j, start, end, price), value in zip(options, values):
            reply = dialogue[j]["text"]
            marked = f"{vertical} [BUYER] {reply[max(0, start - 200) : start]} <PRICE> {price} </PRICE> {reply[end : end + 200]}"
            nearby = range(max(0, j - 2), min(len(dialogue), j + 3))
            context = " ".join(
                f"[{'SELLER' if dialogue[k]['side'] else 'BUYER'}] {dialogue[k]['text'][:250]}"
                for k in nearby
                if j != k
            )
            prompts.append((marked, context))
            extras.append(
                [
                    np.log1p(value),
                    sum(other > value for other in values),
                    duplicates[price],
                    bool(re.match(r"\s*[-–—]\s*\d", reply[end:])),
                    bool(re.search(r"\d\s*[-–—]\s*$", reply[:start])),
                ]
            )
    first, second = zip(*prompts)
    tokens = tokenizer(
        list(first), list(second), truncation="longest_first", max_length=max_length
    )
    print(f"Prepared {len(y)} candidates", flush=True)
    return tokens, np.column_stack([numeric, extras]), y, ids, spans


def batches(indices, tokens, tokenizer, size):
    for offset in range(0, len(indices), size):
        selected = indices[offset : offset + size]
        batch = [{key: value[i] for key, value in tokens.items()} for i in selected]
        yield (
            selected,
            tokenizer.pad(batch, return_tensors="pt", pad_to_multiple_of=8).to("cuda"),
        )


def fit_fold(fold, train, predict, tokens, labels, tokenizer, args):
    print(f"Loading encoder, fold {fold}", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=2, attn_implementation="sdpa"
    ).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    rng = np.random.default_rng(42 + fold)
    for epoch in range(args.epochs):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for step, (selected, batch) in enumerate(
            batches(rng.permutation(train), tokens, tokenizer, args.batch_size), 1
        ):
            target = torch.tensor(labels[selected], dtype=torch.long, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch, labels=target).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 100 == 0:
                peak = torch.cuda.max_memory_reserved() / 2**30
                print(
                    f"fold={fold} epoch={epoch + 1} step={step} loss={loss.item():.4f} peak_reserved_GiB={peak:.2f}",
                    flush=True,
                )
    model.save_pretrained(args.output / f"encoder_{fold}")
    tokenizer.save_pretrained(args.output / f"encoder_{fold}")
    model.eval()
    logits = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for _, batch in batches(predict, tokens, tokenizer, args.batch_size * 2):
            out = model(**batch).logits.float().cpu().numpy()
            logits.extend(out[:, 1] - out[:, 0])
    return np.asarray(logits)


def probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))


def train(args):
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    train_rows, val, test = map(read, ["train", "val", "test"])
    if args.smoke:
        train_rows, val, test = train_rows[:400], val[:300], test[:100]
    groups = [row[0] for row in train_rows]
    dev_idx, calib_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(
            train_rows, groups=groups
        )
    )
    dev = [train_rows[i] for i in dev_idx]
    calib = [train_rows[i] for i in calib_idx]
    data = dev + calib + val + test
    for part in (calib, val):
        if len(set(row[1] for row in part if row[3] != "NONE")) != 4:
            raise ValueError("Every vertical needs a positive example for scoring")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokens, features, labels, ids, spans = prepare(data, tokenizer, args.max_length)
    n = np.searchsorted(ids, len(dev))
    external = np.arange(n, len(ids))
    logits = np.zeros(len(ids))
    groups = np.array([dev[i][0] for i in ids[:n]])
    folds = GroupKFold(args.folds).split(features[:n], labels[:n], groups=groups)
    for fold, (tr, heldout) in enumerate(folds, 1):
        # If the gold span is missing, the dialog supplies no reliable candidate labels.
        positive_ids = np.unique(ids[labels])
        usable = np.array([data[i][3] == "NONE" for i in ids[tr]]) | np.isin(
            ids[tr], positive_ids
        )
        path = args.output / f"fold_{fold}.npy"
        if path.exists():
            scores = np.load(path)
        else:
            scores = fit_fold(
                fold,
                tr[usable],
                np.r_[heldout, external],
                tokens,
                labels,
                tokenizer,
                args,
            )
            pending = path.with_suffix(".tmp.npy")
            np.save(pending, scores)
            pending.replace(path)
        logits[heldout] = scores[: len(heldout)]
        logits[n:] += scores[len(heldout) :] / args.folds
    grouped = np.empty((len(ids), 2))
    start = 0
    for end in np.r_[np.flatnonzero(np.diff(ids)) + 1, len(ids)]:
        group = logits[start:end]
        grouped[start:end, 0] = group - group.max()
        grouped[start:end, 1] = (group[:, None] < group[None, :]).sum(axis=1)
        start = end
    stacked = np.column_stack((features, logits, grouped))
    viable = np.isin(ids[:n], np.unique(ids[:n][labels[:n]])) | np.array(
        [dev[i][3] == "NONE" for i in ids[:n]]
    )
    tree = CatBoostClassifier(
        iterations=700,
        depth=5,
        learning_rate=0.04,
        verbose=False,
        thread_count=4,
        random_seed=42,
        allow_writing_files=False,
    )
    tree.fit(stacked[:n][viable], labels[:n][viable])
    tree.save_model(str(args.output / "catboost.cbm"))
    scores = {
        "rubert": probability(logits[n:]),
        "ensemble": tree.predict_proba(stacked[n:])[:, 1],
    }
    for name, score in scores.items():
        b, p = best(calib + val + test, score, ids[n:] - len(dev), spans[n:])
        print(f"{name} calibration", flush=True)
        threshold = evaluate(calib, b[: len(calib)], p[: len(calib)])
        print(f"{name} external validation", flush=True)
        evaluate(val, b[len(calib) : -len(test)], p[len(calib) : -len(test)], threshold)
        (args.output / f"{name}_thresholds.json").write_text(
            json.dumps(threshold), encoding="utf8"
        )
        with (args.output / f"{name}_answer.csv").open(
            "w", encoding="utf8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(("chat_id", "target_price"))
            for (chat_id, vertical, _, _), s, price in zip(
                test, b[-len(test) :], p[-len(test) :]
            ):
                writer.writerow(
                    (chat_id, price if s >= threshold[vertical] else "NONE")
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    config = json.dumps({k: str(v) for k, v in vars(args).items()}, sort_keys=True)
    if config_path.exists() and config_path.read_text() != config:
        raise ValueError("Use a new output directory for changed training settings")
    config_path.write_text(config)
    train(args)
