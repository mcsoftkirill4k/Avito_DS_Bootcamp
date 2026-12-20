"""Повтор финального этапа на сохранённых выходах моделей."""

import csv
import hashlib
import json
import math
from ctypes import c_float
from pathlib import Path
from audit import read

ROOT = Path(__file__).parent / "artifacts"
VERTICALS = ("Goods", "Realty", "Services", "Transport")
DIGEST = {
    "val": "b31c631ec3d3bc3694568c2d338f8dcceec51cb1b4fe5798061691b5c3d464c5",
    "test": "2b431cbf9971d4b206c92367e6b8fd9411cb6e0b74f40b071207d362a35b6594",
}


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def probability(trees, x):
    # У симметричных деревьев номер листа задают биты пройденных условий.
    logit = 0.0
    x = [c_float(value).value for value in x]
    for splits, leaves in trees:
        index = sum(
            1 << j for j, (column, border) in enumerate(splits) if x[column] > border
        )
        logit += leaves[index]
    return 1 / (1 + math.exp(-logit))


def extract(dialogue, loc):
    j, start, end = loc
    if j == -1:
        return "NONE"
    if not (0 <= j < len(dialogue) and 0 <= start < end <= len(dialogue[j]["text"])):
        raise ValueError("Invalid offset")
    return dialogue[j]["text"][start:end]


def choose(v, d, features, arbiter, service):
    a, b, c, confidence, role_a, role_c = features
    base, bert, qwen = [extract(d, loc) for loc in (a, b, c)]
    if v == "Realty":
        return base
    if v == "Services":
        if base == qwen:
            return base
        x = [
            1,
            base == "NONE",
            qwen == "NONE",
            len(base),
            len(qwen),
            role_a,
            role_c,
            len(d),
        ]
        threshold = 0.65 if base == "NONE" else 0.82 if qwen == "NONE" else 1.01
        return qwen if probability(service, x) >= threshold else base
    choices = [base, bert, qwen]

    def score(s):
        x = [
            *(s == p for p in choices),
            s == "NONE",
            len(s),
            confidence,
            len(d),
            *(v == w for w in VERTICALS),
        ]
        return probability(arbiter, x)

    probs = {s: score(s) for s in choices}
    top = max(probs, key=probs.get)
    return (
        top
        if probs[top] - probs[base] >= {"Goods": 0.25, "Transport": 0.05}[v]
        else base
    )


def predict(part):
    rows = read(part)
    if (
        hashlib.sha256(json.dumps([r[:3] for r in rows]).encode()).hexdigest()
        != DIGEST[part]
    ):
        raise ValueError("Нужны исходные CSV с исходным порядком строк")
    cache = load("features")
    features = cache[:3621] if part == "val" else cache[3621:]
    models = load("arbiter_public"), load("service_public")
    for (key, v, d, t), f in zip(rows, features, strict=True):
        yield key, v, t, extract(d, f[0]), choose(v, d, f, *models)


def report(rows, column=-1):
    scores = []
    for v in VERTICALS:
        pairs = [(r[2], r[column]) for r in rows if r[1] == v]
        p = sum(a != "NONE" for t, a in pairs)
        t_count = sum(t != "NONE" for t, a in pairs)
        c = sum(t == a != "NONE" for t, a in pairs)
        scores.append(2 * c / (p + t_count))
        print(v, len(pairs), p, t_count, c, round(scores[-1], 5))
    print("Macro-F1", round(sum(scores) / 4, 5))


if __name__ == "__main__":
    report(list(predict("val")))
    result = list(predict("test"))
    assert len(result) == 3349 and all(a and a == a.strip() for *_, a in result)
    with open("answer.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((key, a) for key, *_, a in result)
