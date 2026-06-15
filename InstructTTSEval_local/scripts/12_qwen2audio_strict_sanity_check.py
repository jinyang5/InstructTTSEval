import argparse
import csv
import importlib
import json
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm


strict_module = importlib.import_module("11_qwen2audio_strict_dimension_judge")
DIMENSIONS = strict_module.DIMENSIONS
flatten_result = strict_module.flatten_result
load_model = strict_module.load_model
make_error_row = strict_module.make_error_row
resolve_audio_path = strict_module.resolve_audio_path
strict_judge_one = strict_module.strict_judge_one

sanity_module = importlib.import_module("09_qwen2audio_sanity_check")
contradictory_instruction = sanity_module.contradictory_instruction


def bool_from_value(value):
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "是"}:
        return True
    if text in {"false", "0", "no", "否"}:
        return False
    return None


def read_existing(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {f"{row['id']}::{row['test_type']}": row for row in csv.DictReader(f) if row.get("id")}


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "task",
        "test_type",
        "text",
        "audio_path",
        "original_instruction",
        "test_instruction",
        "mentioned_count",
        "dimension_score",
        "strict_consistency",
        "strict_score_1_5",
        "missing_or_wrong_attributes",
        "critical_no_attributes",
        "model_reason",
        "raw_response",
        "error",
    ]
    for dim in DIMENSIONS:
        fields.extend([f"{dim}_mentioned", f"{dim}_match", f"{dim}_evidence"])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_matched_rows(path: Path, manifest: pd.DataFrame) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    meta = {str(row["id"]): row for row in manifest.to_dict("records")}
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = row.get("id", "")
            item = meta.get(sid, {})
            if not sid or row.get("error"):
                continue
            copied = dict(row)
            copied["test_type"] = "matched"
            copied["original_instruction"] = item.get("instruction", row.get("instruction", ""))
            copied["test_instruction"] = item.get("instruction", row.get("instruction", ""))
            rows.append(copied)
    return rows


def make_tests(manifest: pd.DataFrame, seed: int) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    items = manifest.to_dict("records")
    instructions = [item["instruction"] for item in items]
    shuffled = instructions[:]
    for _ in range(20):
        rng.shuffle(shuffled)
        if all(shuffled[i] != instructions[i] for i in range(len(instructions))):
            break

    tests = []
    for idx, item in enumerate(items):
        base = {
            "id": item["id"],
            "task": item.get("task", ""),
            "text": item.get("text", ""),
            "audio_path": item.get("audio_path", ""),
            "original_instruction": item.get("instruction", ""),
        }
        tests.append({**base, "test_type": "matched", "test_instruction": item.get("instruction", "")})
        tests.append({**base, "test_type": "mismatched", "test_instruction": shuffled[idx]})
        tests.append(
            {
                **base,
                "test_type": "contradictory",
                "test_instruction": contradictory_instruction(item.get("instruction", "")),
            }
        )
    return tests


def summarize(rows: List[Dict[str, object]]) -> Dict:
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    for column in ["strict_consistency", "dimension_score", "error", "test_type"]:
        if column not in df.columns:
            df[column] = ""
    df["strict_bool"] = df["strict_consistency"].map(bool_from_value)
    df["strict_num"] = df["strict_bool"].map({True: 1, False: 0})
    df["dimension_score_num"] = pd.to_numeric(df["dimension_score"], errors="coerce")
    summary = {
        "total_rows": int(len(df)),
        "errors": int(df["error"].astype(str).replace("", pd.NA).notna().sum()),
        "by_test_type": {},
        "warning": "",
    }
    for test_type, group in df.groupby("test_type"):
        summary["by_test_type"][test_type] = {
            "samples": int(len(group)),
            "valid_consistency": int(group["strict_num"].notna().sum()),
            "strict_consistency": float(group["strict_num"].mean()),
            "avg_dimension_score": float(group["dimension_score_num"].mean()),
        }

    matched = summary["by_test_type"].get("matched", {}).get("strict_consistency")
    mismatched = summary["by_test_type"].get("mismatched", {}).get("strict_consistency")
    contradictory = summary["by_test_type"].get("contradictory", {}).get("strict_consistency")
    warnings = []
    if matched is not None and mismatched is not None:
        summary["matched_minus_mismatched"] = float(matched - mismatched)
        if mismatched > 0.6:
            warnings.append("mismatched strict consistency > 60%; Qwen2-Audio may not be suitable as a strict judge")
    if matched is not None and contradictory is not None:
        summary["matched_minus_contradictory"] = float(matched - contradictory)
        if contradictory > 0.4:
            warnings.append("contradictory strict consistency remains high")
    summary["warning"] = "; ".join(warnings)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict dimension judge sanity check.")
    parser.add_argument("--model_path", default="E:/project/model/Qwen2-Audio-7B-Instruct")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/qwen2audio_strict_sanity_check.csv")
    parser.add_argument("--summary", default="InstructTTSEval_local/results/qwen2audio_strict_sanity_summary.json")
    parser.add_argument("--matched_scores", default="InstructTTSEval_local/results/qwen2audio_dimension_judge.csv")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=900)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    if args.limit and args.limit > 0:
        manifest = manifest.head(args.limit)

    tests = make_tests(manifest, seed=args.seed)
    output_path = Path(args.output)
    existing = read_existing(output_path)
    rows: List[Dict[str, object]] = list(existing.values())
    done = set(existing.keys())
    for row in load_matched_rows(Path(args.matched_scores), manifest):
        key = f"{row.get('id')}::matched"
        if key not in done:
            rows.append(row)
            done.add(key)
    if rows:
        write_rows(output_path, rows)

    model, processor = load_model(args.model_path, args.dtype)

    for item in tqdm(tests, desc="Strict sanity"):
        key = f"{item['id']}::{item['test_type']}"
        current = next((r for r in rows if f"{r.get('id')}::{r.get('test_type')}" == key), {})
        if key in done and not current.get("error"):
            continue
        base = {
            "id": item["id"],
            "task": item["task"],
            "test_type": item["test_type"],
            "text": item["text"],
            "audio_path": item["audio_path"],
            "original_instruction": item["original_instruction"],
            "test_instruction": item["test_instruction"],
            "instruction": item["test_instruction"],
            "error": "",
        }
        try:
            result = strict_judge_one(
                model=model,
                processor=processor,
                audio_path=resolve_audio_path(base["audio_path"], Path(args.manifest)),
                text=base["text"],
                instruction=base["test_instruction"],
                max_new_tokens=args.max_new_tokens,
            )
            row = flatten_result(base, result)
            row["original_instruction"] = item["original_instruction"]
            row["test_instruction"] = item["test_instruction"]
        except Exception as exc:
            row = make_error_row(base, exc)
            row["original_instruction"] = item["original_instruction"]
            row["test_instruction"] = item["test_instruction"]

        if key in done:
            rows = [row if f"{r.get('id')}::{r.get('test_type')}" == key else r for r in rows]
        else:
            rows.append(row)
            done.add(key)
        write_rows(output_path, rows)

    summary = summarize(rows)
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
