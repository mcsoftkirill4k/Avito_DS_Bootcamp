from .common import *
from baseline import candidates, verts
import re
import torch
from transformers import AutoModel, AutoTokenizer

torch.manual_seed(42)
root = Path("runs/synthetic")
out = root / "bert_role"
out.mkdir(exist_ok=True)
reference = ROOT / "span"
ROLE_NAMES = (
    "purchase_price",
    "measurement_or_count",
    "schedule",
    "secondary_payment",
    "model_or_other_price",
)
MEASURE = re.compile(
    r"^\s*(?:см|мм|м²|кв\.?\s*м|штук|деталей|карточек|кг|км)(?!\w)", re.I
)
TIME = re.compile(r"^\s*(?:утра|вечера|часов|минут|числа|суток)(?!\w)", re.I)
SECONDARY = re.compile(
    r"(?:доставк\w*|залог|скидк\w*|доплат\w*)\s*(?:на|в|будет|стоит|около)?\s*$", re.I
)
MODEL = re.compile(r"(?:артикул|версия|модель|номер брони)\s*$", re.I)
SYNTH_GROUPS = {
    1: {"dimension", "quantity", "area", "mileage", "distance", "weight", "voltage"},
    2: {"time", "date", "duration", "booking"},
    3: {"secondary_fee", "delivery", "discount"},
    4: {"model", "listing_price", "other_price", "withdrawn_offer"},
}


def options(dialog, wanted=None):
    spans = {(j, a, b, s) for j, a, b, s in candidates(dialog) if not dialog[j]["side"]}
    if wanted and wanted != "NONE":
        for j, msg in enumerate(dialog):
            if not msg["side"]:
                spans.update(
                    (j, m.start(), m.end(), wanted)
                    for m in re.finditer(
                        r"(?<!\d)" + re.escape(wanted) + r"(?!\d)", msg["text"]
                    )
                )
    return sorted(spans)


def features(dialog, opt):
    j, a, b, span = opt
    text = dialog[j]["text"]
    prev_seller = next(
        (m["text"][-320:] for m in reversed(dialog[:j]) if m["side"]), ""
    )
    prefix = " ".join(
        ("Seller: " if m["side"] else "Buyer: ") + m["text"][-180:]
        for m in dialog[max(0, j - 3) : j]
    )
    marked = (
        text[max(0, a - 260) : a]
        + " [NUM_START] "
        + span
        + " [NUM_END] "
        + text[b : b + 260]
    )
    return (
        "Services. Buyer: "
        + marked
        + " Previous seller: "
        + prev_seller
        + " Context: "
        + prefix
    )


def weak_role(dialog, opt):
    j, a, b, _ = opt
    text = dialog[j]["text"]
    left, right = text[max(0, a - 50) : a], text[b : b + 40]
    # Weak negatives use a local cue and only come from NONE dialogues.
    if MEASURE.search(right):
        return 1
    if TIME.search(right):
        return 2
    if SECONDARY.search(left):
        return 3
    if MODEL.search(left):
        return 4
    return None


real = []
counts = {name: 0 for name in ROLE_NAMES}
for key, v, dialog, target in fit:
    if v != "Services":
        continue
    for opt in options(dialog, target):
        role = (
            0
            if target != "NONE" and opt[3] == target
            else weak_role(dialog, opt)
            if target == "NONE"
            else None
        )
        if role is not None:
            counts[ROLE_NAMES[role]] += 1
            real.append(dict(chat_id=key, role=role, text=features(dialog, opt)))
synthetic = []
for name in ["train_balanced.jsonl", "bert_error_1000.jsonl"]:
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["vertical"] != "Services":
            continue
        for c in r["candidates"]:
            role = (
                0
                if c["is_target"]
                else next(
                    (i for i, names in SYNTH_GROUPS.items() if c["role"] in names), None
                )
            )
            if role is not None:
                opt = (c["message_index"], c["start"], c["end"], c["text"])
                synthetic.append(dict(role=role, text=features(r["payload"], opt)))
print("Synthetic candidate rows", len(synthetic), flush=True)

name = "deepvk/RuModernBERT-base"
tok = AutoTokenizer.from_pretrained(name, revision="patched-tokenizer")
encoder = AutoModel.from_pretrained(
    name, revision="patched-tokenizer", attn_implementation="sdpa"
)
state = torch.load(reference / "span.pt", map_location="cpu")
encoder.load_state_dict(state["encoder"])
del state
tok.add_special_tokens({"additional_special_tokens": ["[NUM_START]", "[NUM_END]"]})
encoder.resize_token_embeddings(len(tok))
encoder.cuda()
head = torch.nn.Linear(encoder.config.hidden_size * 2, len(ROLE_NAMES)).cuda()
optimizer = torch.optim.AdamW(
    [
        {"params": encoder.parameters(), "lr": 8e-6},
        {"params": head.parameters(), "lr": 5e-5},
    ]
)
markers = [tok.convert_tokens_to_ids(s) for s in ("[NUM_START]", "[NUM_END]")]


def forward(texts):
    batch = tok(
        texts, max_length=384, truncation=True, padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = encoder(**batch).last_hidden_state
        positions = [
            (batch["input_ids"] == token).int().argmax(dim=1) for token in markers
        ]
        ar = torch.arange(len(texts), device="cuda")
        return head(torch.cat([h[ar, pos] for pos in positions], dim=-1)).float()


data = real + synthetic
rng = np.random.default_rng(42)
encoder.train()
for epoch in range(1, 4):
    rng.shuffle(data)
    for start in range(0, len(data), 8):
        batch = data[start : start + 8]
        y = torch.tensor([r["role"] for r in batch], device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(forward([r["text"] for r in batch]), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*encoder.parameters(), *head.parameters()], 1.0)
        optimizer.step()
        if start % 400 == 0:
            print(epoch, start, len(data), loss.item(), flush=True)
torch.save(
    dict(encoder=encoder.state_dict(), head=head.state_dict(), roles=ROLE_NAMES),
    out / "role.pt",
)
tok.save_pretrained(out / "tokenizer")


proposals = [
    np.load(ROOT / n / "predictions.npz")["answers"] for n in ("stack", "qwen")
]
scores = np.zeros((len(rows), 2))
encoder.eval()
audit = []
for i, (_, v, d, _) in enumerate(rows):
    if v not in ("Services", "Realty"):
        continue
    for j, p in enumerate(proposals):
        if p[i] != "NONE":
            audit.extend(
                (i, j, features(d, o)) for o in options(d, p[i]) if o[3] == p[i]
            )
with torch.inference_mode():
    for start in range(0, len(audit), 16):
        batch = audit[start : start + 16]
        values = forward([r[2] for r in batch]).softmax(-1)[:, 0].tolist()
        for (i, j, _), p in zip(batch, values):
            scores[i, j] = max(scores[i, j], p)
np.savez(OUT / "roles.npz", keys=keys, scores=scores)
