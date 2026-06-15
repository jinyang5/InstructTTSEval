import argparse
import json
from collections import Counter, defaultdict

from common import FIELD_MAP, TASKS, expand_official_record, iter_data_files, read_records, resolve_dataset_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect InstructTTSEval dataset structure and fields.")
    parser.add_argument("--dataset_root", default=None, help="Dataset root. Defaults to the official repo root.")
    args = parser.parse_args()

    root = resolve_dataset_root(args.dataset_root)
    print(f"Dataset root: {root}")
    print("FIELD_MAP:")
    print(json.dumps(FIELD_MAP, ensure_ascii=False, indent=2))

    files = iter_data_files(root)
    print(f"\nData files ({len(files)}):")
    for file in files:
        print(f"- {file.relative_to(root) if file.is_relative_to(root) else file}")

    by_task = defaultdict(list)
    field_counter = Counter()
    split_counter = Counter()

    for file in files:
        try:
            records = read_records(file)
        except Exception as exc:
            print(f"[WARN] Failed to read {file}: {exc}")
            continue
        split_counter[file.parent.name] += len(records)
        for idx, sample in enumerate(records):
            field_counter.update(sample.keys())
            for item in expand_official_record(sample, file, idx):
                if item["task"] in TASKS and len(by_task[item["task"]]) < 2:
                    by_task[item["task"]].append((file, idx, item, sample))

    print("\nSplits / parent directories:")
    for split, count in split_counter.most_common():
        print(f"- {split}: {count}")

    print("\nTop-level fields:")
    for field, count in field_counter.most_common():
        print(f"- {field}: {count}")

    print("\nSamples:")
    for task in TASKS:
        print(f"\n[{task}]")
        for file, idx, item, raw in by_task.get(task, []):
            preview = {
                "file": str(file),
                "index": idx,
                "id": item["id"],
                "source_id": item.get("source_id"),
                "lang": item["lang"],
                "task": item["task"],
                "text": item["text"],
                "instruction": item["instruction"],
                "reference_audio": item["reference_audio"],
                "raw_top_level_keys": list(raw.keys()),
            }
            print(json.dumps(preview, ensure_ascii=False, indent=2))

    missing = [task for task in TASKS if not by_task.get(task)]
    if missing:
        print(f"\n[WARN] Missing task samples: {', '.join(missing)}. Check --dataset_root or FIELD_MAP.")


if __name__ == "__main__":
    main()
