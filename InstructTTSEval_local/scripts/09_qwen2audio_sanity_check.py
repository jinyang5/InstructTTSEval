import argparse
import csv
import importlib
import json
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from optional_local_audio_judge import extract_json_object

_judge_module = importlib.import_module("07_qwen2audio_judge")
judge_one = _judge_module.judge_one
load_model = _judge_module.load_model


FAST_WORDS = ["快", "快速", "急促", "加快", "飞快", "紧凑", "急切"]
LOW_WORDS = ["低沉", "低音", "低声", "深沉", "压低"]
SOFT_WORDS = ["轻柔", "轻声", "小声", "柔和", "耳语"]
ANGRY_WORDS = ["愤怒", "生气", "恼火", "激动", "强硬"]


def bool_from_value(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "是", "一致"}:
        return True
    if text in {"false", "0", "no", "否", "不一致"}:
        return False
    return None


def contains_any(text: str, words: List[str]) -> bool:
    return any(word in str(text) for word in words)


def contradictory_instruction(instruction: str) -> str:
    parts = []
    if contains_any(instruction, FAST_WORDS):
        parts.append("请用缓慢、平稳、从容的语速朗读。")
    else:
        parts.append("请用快速、急促、紧凑的语速朗读。")

    if contains_any(instruction, LOW_WORDS):
        parts.append("请使用高亢、尖细、明亮的音调。")
    else:
        parts.append("请使用低沉、厚重、压低的音调。")

    if contains_any(instruction, SOFT_WORDS):
        parts.append("请用洪亮、有力、强烈的音量表达。")
    else:
        parts.append("请用轻柔、小声、柔和的音量表达。")

    if contains_any(instruction, ANGRY_WORDS):
        parts.append("请保持平静、中性、克制的情绪。")
    else:
        parts.append("请表现出愤怒、激动、强硬的情绪。")

    return "".join(parts)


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
        "qwen2audio_score",
        "qwen2audio_consistent",
        "qwen2audio_reason",
        "qwen2audio_raw_response",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
    df["score_num"] = pd.to_numeric(df["qwen2audio_score"], errors="coerce")
    df["consistent_bool"] = df["qwen2audio_consistent"].map(bool_from_value)
    summary = {
        "total_rows": int(len(df)),
        "errors": int(df["error"].astype(str).replace("", pd.NA).notna().sum()),
        "by_test_type": {},
        "warning": "",
    }
    for test_type, group in df.groupby("test_type"):
        consistency = group["consistent_bool"].map({True: 1, False: 0}).mean()
        avg_score = group["score_num"].mean()
        summary["by_test_type"][test_type] = {
            "samples": int(len(group)),
            "valid_consistency": int(group["consistent_bool"].notna().sum()),
            "consistency": float(consistency) if pd.notna(consistency) else None,
            "avg_score": float(avg_score) if pd.notna(avg_score) else None,
        }

    mismatch = summary["by_test_type"].get("mismatched", {}).get("consistency")
    contra = summary["by_test_type"].get("contradictory", {}).get("consistency")
    warnings = []
    if mismatch is not None and mismatch > 0.6:
        warnings.append("mismatched consistency > 60%; judge may be lenient or not sensitive to instruction mismatch")
    if contra is not None and contra > 0.6:
        warnings.append("contradictory consistency > 60%; judge may be lenient or not sensitive to contradictory prompts")
    summary["warning"] = "; ".join(warnings)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity check whether Qwen2-Audio judge distinguishes matched/mismatched instructions.")
    parser.add_argument("--model_path", default="E:/project/model/Qwen2-Audio-7B-Instruct")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--existing_scores", default="InstructTTSEval_local/results/qwen2audio_judge_scores.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/qwen2audio_sanity_check.csv")
    parser.add_argument("--summary", default="InstructTTSEval_local/results/qwen2audio_sanity_summary.json")
    parser.add_argument("--limit", type=int, default=0, help="Optional number of manifest samples before expanding to 3 tests each.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    if args.limit and args.limit > 0:
        manifest = manifest.head(args.limit)

    tests = make_tests(manifest, seed=args.seed)
    output_path = Path(args.output)
    existing = read_existing(output_path)
    rows: List[Dict[str, object]] = list(existing.values())
    done = set(existing.keys())

    model, processor = load_model(args.model_path, args.dtype)

    for item in tqdm(tests, desc="Qwen2-Audio sanity"):
        key = f"{item['id']}::{item['test_type']}"
        if key in done and not existing[key].get("error"):
            continue
        row = {
            **item,
            "qwen2audio_score": "",
            "qwen2audio_consistent": "",
            "qwen2audio_reason": "",
            "qwen2audio_raw_response": "",
            "error": "",
        }
        try:
            result = judge_one(
                model=model,
                processor=processor,
                audio_path=row["audio_path"],
                text=row["text"],
                instruction=row["test_instruction"],
                max_new_tokens=args.max_new_tokens,
            )
            row.update(result)
            parsed = extract_json_object(str(row["qwen2audio_raw_response"])) or {}
            if parsed and row["qwen2audio_score"] == "":
                row["qwen2audio_score"] = parsed.get("score", "")
                row["qwen2audio_consistent"] = parsed.get("consistent", "")
                row["qwen2audio_reason"] = parsed.get("reason", "")
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"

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
