import argparse
import json
import random
from collections import defaultdict

from common import TASKS, iter_normalized_samples, resolve_dataset_root, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a small local subset from InstructTTSEval.")
    parser.add_argument("--dataset_root", default=None, help="Dataset root. Defaults to the official repo root.")
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--num_per_task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="InstructTTSEval_local/data/zh_60.jsonl")
    args = parser.parse_args()

    root = resolve_dataset_root(args.dataset_root)
    rng = random.Random(args.seed)
    grouped = defaultdict(list)
    debug_missing = []

    for item in iter_normalized_samples(root):
        missing = [k for k in ("id", "lang", "task", "text", "instruction") if not item.get(k)]
        if missing:
            if len(debug_missing) < 10:
                debug_missing.append({"missing": missing, "sample": item})
            continue
        if item["lang"].lower() == args.lang.lower() and item["task"] in TASKS:
            grouped[item["task"]].append(item)

    selected = []
    for task in TASKS:
        rows = grouped[task]
        rng.shuffle(rows)
        take = rows[: args.num_per_task]
        selected.extend(take)
        print(f"{task}: found={len(rows)}, selected={len(take)}")

    if debug_missing:
        print("\n[DEBUG] Samples with missing fields. Edit FIELD_MAP in common.py if needed:")
        for item in debug_missing:
            print(json.dumps(item, ensure_ascii=False, indent=2))

    write_jsonl(args.output, selected)
    print(f"\nWrote {len(selected)} samples to {args.output}")


if __name__ == "__main__":
    main()
