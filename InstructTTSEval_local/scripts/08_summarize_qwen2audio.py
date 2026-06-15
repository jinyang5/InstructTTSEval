import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Qwen2-Audio judge scores.")
    parser.add_argument("--scores", default="InstructTTSEval_local/results/qwen2audio_judge_scores.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/qwen2audio_summary.json")
    args = parser.parse_args()

    df = pd.read_csv(args.scores)
    df["score"] = pd.to_numeric(df["qwen2audio_score"], errors="coerce")
    df["consistent_num"] = df["qwen2audio_consistent"].astype(str).str.lower().map({"true": 1, "false": 0})

    summary = {
        "total_samples": int(len(df)),
        "valid_scores": int(df["score"].notna().sum()),
        "errors": int(df["error"].notna().sum()) if "error" in df else 0,
        "overall_avg_score_1_5": float(df["score"].mean()),
        "overall_consistency_rate": float(df["consistent_num"].mean()),
        "by_task": {},
    }
    for task, group in df.groupby("task"):
        summary["by_task"][task] = {
            "samples": int(len(group)),
            "valid_scores": int(group["score"].notna().sum()),
            "avg_score_1_5": float(group["score"].mean()),
            "consistency_rate": float(group["consistent_num"].mean()),
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for task in ("APS", "DSD", "RP"):
        item = summary["by_task"].get(task, {})
        print(f"{task} avg score: {item.get('avg_score_1_5', 0):.2f}")
        print(f"{task} consistency: {item.get('consistency_rate', 0) * 100:.1f}")
    print(f"Overall avg score: {summary['overall_avg_score_1_5']:.2f}")
    print(f"Overall consistency: {summary['overall_consistency_rate'] * 100:.1f}")


if __name__ == "__main__":
    main()
