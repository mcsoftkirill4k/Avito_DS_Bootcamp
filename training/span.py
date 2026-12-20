from .common import *
import torch
from transformers import AutoModel, AutoTokenizer
from torch.nn.functional import cross_entropy

torch.manual_seed(42)
name = "deepvk/RuModernBERT-base"
revision = "patched-tokenizer"
tok = AutoTokenizer.from_pretrained(name, revision=revision)
encoder = AutoModel.from_pretrained(
    name, revision=revision, attn_implementation="sdpa"
).cuda()
head = torch.nn.Linear(encoder.config.hidden_size, 2).cuda()
optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=2e-5)


def windows(data, training):
    for i, (_, v, d, t) in enumerate(data):
        text = v + "\n"
        regions = []
        gold = []
        for m in d:
            text += "Продавец: " if m["side"] else "Покупатель: "
            start = len(text)
            text += m["text"]
            if not m["side"]:
                regions.append((start, len(text)))
                if training and t != "NONE" and t in m["text"]:
                    a = start + m["text"].index(t)
                    gold.append((a, a + len(t)))
            text += "\n"
        if training and t != "NONE" and not gold:
            continue
        chunks = tok(
            text,
            max_length=384,
            stride=80,
            truncation=True,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
        )
        for tokens, offsets in zip(chunks["input_ids"], chunks["offset_mapping"]):
            target = (0, 0)
            for a, b in gold:
                left = next((k for k, (x, y) in enumerate(offsets) if x <= a < y), None)
                right = next(
                    (k for k, (x, y) in enumerate(offsets) if x < b <= y), None
                )
                if left is not None and right is not None:
                    target = (left, right)
                    break
            yield tokens, target, i, text, regions, offsets


def forward(batch):
    inputs = tok.pad(
        [{"input_ids": w[0]} for w in batch], return_tensors="pt", pad_to_multiple_of=8
    ).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = head(encoder(**inputs).last_hidden_state).float()
    return logits.masked_fill(~inputs.attention_mask.bool().unsqueeze(-1), -1e4)


train = list(windows(fit, True))
rng = np.random.default_rng(42)
for epoch in range(3):
    encoder.train()
    rng.shuffle(train)
    for j in range(0, len(train), 8):
        batch = train[j : j + 8]
        optimizer.zero_grad(set_to_none=True)
        logits = forward(batch)
        targets = torch.tensor([w[1] for w in batch], device="cuda")
        loss = cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*encoder.parameters(), *head.parameters()], 1.0)
        optimizer.step()
        if j % 800 == 0:
            print("epoch", epoch + 1, j, len(train), "loss", loss.item())
    torch.save(
        {"encoder": encoder.state_dict(), "head": head.state_dict()}, OUT / "span.pt"
    )
encoder.eval()
answers = np.full(len(rows), "NONE", object)
margin = np.full(len(rows), -100.0)
samples = list(windows(rows, False))
with torch.inference_mode():
    for j in range(0, len(samples), 12):
        batch = samples[j : j + 12]
        for (_, _, i, text, regions, offsets), logits in zip(
            batch, forward(batch).cpu().numpy()
        ):
            for l in logits[: len(offsets), 0].argsort()[-16:]:
                if l == 0:
                    continue
                a = offsets[l][0]
                for r in range(l, min(len(offsets), l + 16)):
                    b = offsets[r][1]
                    score = logits[l, 0] + logits[r, 1] - logits[0].sum()
                    if (
                        b > a
                        and score > margin[i]
                        and any(x <= a < b <= y for x, y in regions)
                        and text[a:b].strip()
                    ):
                        margin[i] = score
                        answers[i] = text[a:b].strip()
report(1 / (1 + np.exp(-margin)), answers)
