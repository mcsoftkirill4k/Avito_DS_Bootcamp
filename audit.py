import csv
import json
from pathlib import Path


def read(part):
    with (Path("data") / f"{part}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [
            (
                r["chat_id"],
                r["vertical"],
                json.loads(r["payload"]),
                r.get("target", "NONE"),
            )
            for r in csv.DictReader(f)
        ]
    if part != "train" and len(set(r[0] for r in rows)) != len(rows):
        raise ValueError(f"Duplicate chat_id in {part}")
    return rows
