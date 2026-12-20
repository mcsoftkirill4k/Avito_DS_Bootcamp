import csv
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from audit import read
from baseline import evaluate

import os

ROOT = Path("runs/retrain")
OUT = ROOT / os.environ.get("PRICE_STAGE", "scratch")
OUT.mkdir(parents=True, exist_ok=True)


def split(rows, fraction, seed):
    groups = [row[0] for row in rows]
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(
            rows, groups=groups
        )
    )
    return [rows[i] for i in a], [rows[i] for i in b]


fit, held = split(read("train"), 0.15, 42)
meta, calibration = split(held, 0.3, 92)
stack_rows, judge_rows = split(meta, 0.4, 321)
meta = stack_rows + judge_rows
val, test = read("val"), read("test")
rows = meta + calibration + val + test
keys = np.asarray([r[0] for r in rows])
cal = slice(len(meta), len(held))
validation = slice(len(held), len(held) + len(val))


def report(scores, answers, fixed=None):
    assert len(scores) == len(rows) == len(answers)
    print("Calibration P T C F1")
    thresholds = evaluate(calibration, scores[cal], answers[cal], fixed)
    print("Validation P T C F1")
    evaluate(val, scores[validation], answers[validation], thresholds)
    (OUT / "thresholds.json").write_text(json.dumps(thresholds))
    with (OUT / "answer.tmp").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for (cid, v, d, _), s, p in zip(
            test, scores[-len(test) :], answers[-len(test) :]
        ):
            answer = p if s >= thresholds[v] else "NONE"
            assert answer and (
                answer == "NONE"
                or any(not m["side"] and answer in m["text"] for m in d)
            )
            writer.writerow([cid, answer])
    (OUT / "answer.tmp").replace(OUT / "answer.csv")
    np.savez(
        OUT / "pending.npz", keys=keys, scores=scores, answers=np.asarray(answers, str)
    )
    (OUT / "pending.npz").replace(OUT / "predictions.npz")
    print("Saved", OUT)
