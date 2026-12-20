"""Run each stage in its own process so GPU memory is released."""

import argparse, os, subprocess, sys
from pathlib import Path
import shutil

stages = [
    "generate",
    "balance",
    "bert_errors",
    "templates",
    "llm",
    "span",
    "context",
    "focus",
    "large",
    "marker",
    "qwen1",
    "qwen2",
    "qwen3",
    "stack",
    "roles",
    "final",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=stages, default=stages[0])
    parser.add_argument("--end", choices=stages, default=stages[-1])
    args = parser.parse_args()
    if stages.index(args.start) > stages.index(args.end):
        parser.error("Invalid stage order")
    for stage in stages[stages.index(args.start) : stages.index(args.end) + 1]:
        name = stage
        module = stage
        extra = []
        if stage in ["context", "focus", "large"]:
            module = "classifier"
        if stage.startswith("qwen") or stage == "marker":
            module = "neural"
            if stage.startswith("qwen"):
                name = "qwen"
            extra = [stage[-1] if name == "qwen" else "0"]
        print("Running", stage, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "training." + module, *extra],
            env=dict(os.environ, PRICE_STAGE=name),
            check=True,
        )
    if args.end == "final":
        shutil.copyfile(Path("runs/retrain/final/answer.csv"), "answer.csv")


if __name__ == "__main__":
    main()
