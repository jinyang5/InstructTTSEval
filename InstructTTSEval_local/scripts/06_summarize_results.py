import argparse
import json
from pathlib import Path

import pandas as pd


def mean_numeric(series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总本地规则评测结果。")
    parser.add_argument("--scores", default="InstructTTSEval_local/results/rule_based_scores.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/summary.json")
    args = parser.parse_args()

    df = pd.read_csv(args.scores, dtype=str).fillna("")
    score_num = pd.to_numeric(df.get("controllability_score", ""), errors="coerce")
    valid = df[score_num.notna()].copy()
    valid["controllability_score"] = score_num[score_num.notna()]

    by_task = {}
    for task, group in valid.groupby("task"):
        by_task[task] = mean_numeric(group["controllability_score"])

    pitch_acc = mean_numeric(df[df["pitch_match"] != ""]["pitch_match"]) if "pitch_match" in df else 0.0
    rate_acc = mean_numeric(df[df["rate_match"] != ""]["rate_match"]) if "rate_match" in df else 0.0
    energy_acc = mean_numeric(df[df["energy_match"] != ""]["energy_match"]) if "energy_match" in df else 0.0
    overall = mean_numeric(valid["controllability_score"]) if len(valid) else 0.0

    summary = {
        "by_task": {
            "APS": by_task.get("APS", 0.0),
            "DSD": by_task.get("DSD", 0.0),
            "RP": by_task.get("RP", 0.0),
        },
        "by_attribute": {
            "pitch_accuracy": pitch_acc,
            "rate_accuracy": rate_acc,
            "energy_accuracy": energy_acc,
        },
        "overall_controllability_score": overall,
        "total_samples": int(len(df)),
        "valid_samples": int(len(valid)),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"APS score: {pct(summary['by_task']['APS'])}")
    print(f"DSD score: {pct(summary['by_task']['DSD'])}")
    print(f"RP score: {pct(summary['by_task']['RP'])}")
    print(f"Pitch acc: {pct(pitch_acc)}")
    print(f"Rate acc: {pct(rate_acc)}")
    print(f"Energy acc: {pct(energy_acc)}")
    print(f"Overall score: {pct(overall)}")


if __name__ == "__main__":
    main()
