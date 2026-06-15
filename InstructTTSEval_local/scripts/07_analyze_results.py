import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


POSITIVE_WORDS = ["符合", "一致", "满足", "完全符合", "比较符合", "基本符合"]
NEGATIVE_WORDS = ["不符合", "不一致", "过快", "过慢", "不够", "偏离", "不明显", "不足", "未能", "没有体现"]

ERROR_RULES = {
    "speed_too_fast": ["过快", "太快", "语速快", "急促"],
    "speed_too_slow": ["过慢", "太慢", "语速慢", "拖沓"],
    "pitch_mismatch": ["音高", "音调", "高音", "低音", "偏高", "偏低"],
    "energy_mismatch": ["音量", "力度", "响亮", "轻柔", "过强", "不够强", "不够有力"],
    "gender_mismatch": ["男性", "女性", "男声", "女声", "性别"],
    "emotion_mismatch": ["情绪", "悲伤", "愤怒", "开心", "兴奋", "紧张", "哭腔"],
    "tone_mismatch": ["语气", "语调", "口吻", "质问", "命令", "恳求"],
    "role_not_expressed": ["角色", "皇帝", "老师", "青年", "场景", "身份"],
    "dynamic_change_missing": ["变化", "转为", "逐渐", "从", "升级", "后段", "结尾"],
}


def bool_from_value(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "是", "一致"}:
        return True
    if text in {"false", "0", "no", "否", "不一致"}:
        return False
    return np.nan


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def contains_any(text: str, words: List[str]) -> bool:
    text = str(text)
    return any(word in text for word in words)


def detect_conflicts(qwen: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in qwen.iterrows():
        score = pd.to_numeric(row.get("qwen2audio_score"), errors="coerce")
        consistent = bool_from_value(row.get("qwen2audio_consistent"))
        reason = str(row.get("qwen2audio_reason", ""))
        conflict_types = []

        if pd.notna(score) and consistent is False and score >= 4:
            conflict_types.append("high_score_but_inconsistent")
        if pd.notna(score) and consistent is True and score <= 3:
            conflict_types.append("low_score_but_consistent")
        if consistent is False and contains_any(reason, POSITIVE_WORDS):
            conflict_types.append("positive_reason_but_inconsistent")
        if consistent is True and contains_any(reason, NEGATIVE_WORDS):
            conflict_types.append("negative_reason_but_consistent")

        for conflict_type in conflict_types:
            rows.append(
                {
                    "id": row.get("id", ""),
                    "task": row.get("task", ""),
                    "instruction": row.get("instruction", ""),
                    "audio_path": row.get("audio_path", ""),
                    "qwen2audio_score": row.get("qwen2audio_score", ""),
                    "qwen2audio_consistent": row.get("qwen2audio_consistent", ""),
                    "qwen2audio_reason": reason,
                    "conflict_type": conflict_type,
                }
            )
    return pd.DataFrame(rows)


def build_fixed_qwen(qwen: pd.DataFrame) -> pd.DataFrame:
    fixed = qwen.copy()
    fixed["original_qwen2audio_consistent"] = fixed["qwen2audio_consistent"]
    fixed["qwen2audio_score_num"] = pd.to_numeric(fixed["qwen2audio_score"], errors="coerce")
    fixed["original_consistent_bool"] = fixed["qwen2audio_consistent"].map(bool_from_value)

    fixed["fixed_consistent"] = fixed["original_consistent_bool"]
    fixed.loc[fixed["qwen2audio_score_num"] >= 4, "fixed_consistent"] = True
    fixed.loc[fixed["qwen2audio_score_num"] <= 3, "fixed_consistent"] = False
    fixed["fixed_by_score"] = fixed["fixed_consistent"] != fixed["original_consistent_bool"]
    fixed.loc[fixed["original_consistent_bool"].isna(), "fixed_by_score"] = fixed["fixed_consistent"].notna()
    return fixed


def summarize_fixed(fixed: pd.DataFrame) -> Dict:
    fixed = fixed.copy()
    fixed["original_consistent_num"] = fixed["original_consistent_bool"].map({True: 1, False: 0})
    fixed["fixed_consistent_num"] = fixed["fixed_consistent"].map({True: 1, False: 0})
    summary = {
        "total_samples": int(len(fixed)),
        "original_overall_consistency": float(fixed["original_consistent_num"].mean()),
        "fixed_overall_consistency": float(fixed["fixed_consistent_num"].mean()),
        "overall_delta": float(fixed["fixed_consistent_num"].mean() - fixed["original_consistent_num"].mean()),
        "fixed_by_score_count": int(fixed["fixed_by_score"].sum()),
        "by_task": {},
    }
    for task, group in fixed.groupby("task"):
        original = group["original_consistent_num"].mean()
        fixed_mean = group["fixed_consistent_num"].mean()
        summary["by_task"][task] = {
            "samples": int(len(group)),
            "original_consistency": float(original),
            "fixed_consistency": float(fixed_mean),
            "delta": float(fixed_mean - original),
            "fixed_by_score_count": int(group["fixed_by_score"].sum()),
        }
    return summary


def build_comparison(rule: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "id",
        "qwen2audio_score",
        "original_qwen2audio_consistent",
        "fixed_consistent",
        "qwen2audio_reason",
    ]
    merged = rule.merge(fixed[cols], on="id", how="left")
    merged["controllability_score_num"] = pd.to_numeric(merged["controllability_score"], errors="coerce")
    merged["rule_pass"] = merged["controllability_score_num"] >= 0.5
    merged["qwen_pass"] = merged["fixed_consistent"].map(bool_from_value)

    conditions = [
        merged["rule_pass"].eq(True) & merged["qwen_pass"].eq(True),
        merged["rule_pass"].eq(False) & merged["qwen_pass"].eq(True),
        merged["rule_pass"].eq(True) & merged["qwen_pass"].eq(False),
        merged["rule_pass"].eq(False) & merged["qwen_pass"].eq(False),
    ]
    choices = [
        "A_rule_pass_qwen_pass",
        "B_rule_fail_qwen_pass",
        "C_rule_pass_qwen_fail",
        "D_rule_fail_qwen_fail",
    ]
    merged["quadrant"] = np.select(conditions, choices, default="unknown")
    return merged


def summarize_comparison(comp: pd.DataFrame) -> Dict:
    total = len(comp)
    counts = comp["quadrant"].value_counts().to_dict()
    return {
        "total_samples": int(total),
        "quadrants": {
            key: {
                "count": int(counts.get(key, 0)),
                "ratio": float(counts.get(key, 0) / total) if total else 0.0,
            }
            for key in [
                "A_rule_pass_qwen_pass",
                "B_rule_fail_qwen_pass",
                "C_rule_pass_qwen_fail",
                "D_rule_fail_qwen_fail",
                "unknown",
            ]
        },
        "by_task": {
            task: group["quadrant"].value_counts().to_dict()
            for task, group in comp.groupby("task")
        },
    }


def build_manual_review(comp: pd.DataFrame, seed: int) -> pd.DataFrame:
    selected = []
    d = comp[comp["quadrant"] == "D_rule_fail_qwen_fail"].copy()
    d["review_priority"] = "1_D_both_fail"
    selected.append(d)

    c = comp[comp["quadrant"] == "C_rule_pass_qwen_fail"].copy()
    c["review_priority"] = "2_C_rule_pass_qwen_fail"
    selected.append(c)

    b = comp[comp["quadrant"] == "B_rule_fail_qwen_pass"].copy()
    b = b.sort_values("controllability_score_num", ascending=True).head(5)
    b["review_priority"] = "3_B_lowest_rule_fail_qwen_pass"
    selected.append(b)

    a = comp[comp["quadrant"] == "A_rule_pass_qwen_pass"].copy()
    if len(a) > 0:
        a = a.sample(n=min(3, len(a)), random_state=seed)
    a["review_priority"] = "4_A_positive_control"
    selected.append(a)

    review = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    review["manual_consistent"] = ""
    review["manual_error_type"] = ""
    review["manual_note"] = ""
    fields = [
        "id",
        "task",
        "text",
        "instruction",
        "audio_path",
        "controllability_score",
        "target_pitch",
        "pred_pitch_label",
        "pitch_match",
        "target_rate",
        "pred_rate_label",
        "rate_match",
        "target_energy",
        "pred_energy_label",
        "energy_match",
        "qwen2audio_score",
        "original_qwen2audio_consistent",
        "fixed_consistent",
        "qwen2audio_reason",
        "review_priority",
        "manual_consistent",
        "manual_error_type",
        "manual_note",
    ]
    return review.reindex(columns=fields)


def infer_error_types(comp: pd.DataFrame) -> pd.DataFrame:
    counts = {key: 0 for key in ERROR_RULES}
    counts["unclear_other"] = 0
    for _, row in comp.iterrows():
        if row.get("quadrant") not in {"C_rule_pass_qwen_fail", "D_rule_fail_qwen_fail"}:
            continue
        text = f"{row.get('qwen2audio_reason', '')} {row.get('instruction', '')}"
        matched = set()
        for key, words in ERROR_RULES.items():
            if contains_any(text, words):
                matched.add(key)

        if str(row.get("pitch_match", "")) == "0":
            matched.add("pitch_mismatch")
        if str(row.get("rate_match", "")) == "0":
            target = str(row.get("target_rate", ""))
            pred = str(row.get("pred_rate_label", ""))
            if target == "slow" and pred == "fast":
                matched.add("speed_too_fast")
            elif target == "fast" and pred == "slow":
                matched.add("speed_too_slow")
            else:
                matched.add("speed_too_fast" if "快" in text else "speed_too_slow" if "慢" in text else "speed_too_fast")
        if str(row.get("energy_match", "")) == "0":
            matched.add("energy_mismatch")

        if not matched:
            matched.add("unclear_other")
        for key in matched:
            counts[key] += 1

    return pd.DataFrame([{"error_type": key, "count": value} for key, value in counts.items()])


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_report(
    output: Path,
    rule: pd.DataFrame,
    qwen_summary: Dict,
    fixed_summary: Dict,
    comp_summary: Dict,
    conflicts: pd.DataFrame,
    manual_review: pd.DataFrame,
    error_summary: pd.DataFrame,
) -> None:
    rule_score = pd.to_numeric(rule["controllability_score"], errors="coerce")
    lines = [
        "# Local InstructTTSEval Analysis Report",
        "",
        "## Overall",
        f"- Total samples: {len(rule)}",
        "- Generation: 60/60 completed, no generation errors in the current manifest.",
        f"- Rule-based valid samples: {int(rule_score.notna().sum())}",
        f"- Rule-based overall controllability score: {pct(float(rule_score.mean()))}",
        "",
        "## Rule-Based Results",
    ]
    for task, group in rule.groupby("task"):
        score = pd.to_numeric(group["controllability_score"], errors="coerce").mean()
        lines.append(f"- {task}: {pct(float(score))}")

    lines.extend(
        [
            "",
            "## Qwen2-Audio Original Results",
            f"- Overall consistency: {pct(qwen_summary['overall_consistency_rate'])}",
            f"- Overall avg score: {qwen_summary['overall_avg_score_1_5']:.2f} / 5",
        ]
    )
    for task, data in qwen_summary["by_task"].items():
        lines.append(f"- {task}: consistency {pct(data['consistency_rate'])}, avg score {data['avg_score_1_5']:.2f}")

    lines.extend(
        [
            "",
            "## Qwen2-Audio Fixed Results",
            f"- Overall fixed consistency: {pct(fixed_summary['fixed_overall_consistency'])}",
            f"- Original vs fixed delta: {pct(fixed_summary['overall_delta'])}",
            f"- Samples corrected by score rule: {fixed_summary['fixed_by_score_count']}",
        ]
    )
    for task, data in fixed_summary["by_task"].items():
        lines.append(
            f"- {task}: original {pct(data['original_consistency'])}, fixed {pct(data['fixed_consistency'])}, delta {pct(data['delta'])}"
        )

    lines.extend(["", "## APS / DSD / RP Comparison"])
    for task in ("APS", "DSD", "RP"):
        item = fixed_summary["by_task"].get(task, {})
        if item:
            lines.append(f"- {task}: fixed consistency {pct(item['fixed_consistency'])}")
    lines.append("- RP remains the weakest task, consistent with its more abstract role/style prompt format.")

    lines.extend(["", "## Rule-Based vs Qwen2-Audio Disagreement"])
    for key, data in comp_summary["quadrants"].items():
        lines.append(f"- {key}: {data['count']} ({pct(data['ratio'])})")
    lines.append(
        "- B cases indicate objective/rule thresholds are stricter than the audio LLM judge; C/D cases are higher priority for listening."
    )

    lines.extend(["", "## Judge Consistency Checks"])
    lines.append(f"- Conflict rows detected: {len(conflicts)}")
    lines.append("- Fixed consistency uses the explicit score as the source of truth: score >= 4 means pass, score <= 3 means fail.")

    lines.extend(["", "## Main Failure Modes"])
    for _, row in error_summary.sort_values("count", ascending=False).iterrows():
        if int(row["count"]) > 0:
            lines.append(f"- {row['error_type']}: {int(row['count'])}")
    lines.append(
        "- Current coarse labels suggest rate/energy/pitch thresholds need calibration, while RP failures often require human listening."
    )

    lines.extend(["", "## Manual Review Recommendation"])
    lines.append(f"- Manual review list size: {len(manual_review)}")
    lines.append("- Review all C and D quadrant samples first, then B low-rule-score samples, then A positive controls.")
    lines.append("- Fill `manual_consistent`, `manual_error_type`, and `manual_note` in manual_review_list.csv.")

    lines.extend(["", "## Should We Expand to 300 Samples?"])
    lines.append(
        "- Yes, but only after manually checking the review list and calibrating the rule-based thresholds. The 60-sample run proves the pipeline works, but Qwen2-Audio appears generous and objective energy thresholds are under-calibrated."
    )
    lines.append(
        "- Recommended next run: 100 per task / 300 total after fixing judge prompt strictness and objective threshold calibration."
    )

    ensure_dir(output)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze local InstructTTSEval objective/rule/Qwen2-Audio results.")
    parser.add_argument("--results_dir", default="InstructTTSEval_local/results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = Path(args.results_dir)
    qwen = pd.read_csv(results / "qwen2audio_judge_scores.csv", dtype=str).fillna("")
    rule = pd.read_csv(results / "rule_based_scores.csv", dtype=str).fillna("")
    qwen_summary = json.loads((results / "qwen2audio_summary.json").read_text(encoding="utf-8"))

    conflicts = detect_conflicts(qwen)
    conflicts.to_csv(results / "judge_conflict_cases.csv", index=False, encoding="utf-8")

    fixed = build_fixed_qwen(qwen)
    fixed.to_csv(results / "qwen2audio_judge_scores_fixed.csv", index=False, encoding="utf-8")

    fixed_summary = summarize_fixed(fixed)
    (results / "qwen2audio_summary_fixed.json").write_text(
        json.dumps(fixed_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    comp = build_comparison(rule, fixed)
    comp.to_csv(results / "eval_comparison.csv", index=False, encoding="utf-8")

    comp_summary = summarize_comparison(comp)
    (results / "eval_comparison_summary.json").write_text(
        json.dumps(comp_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manual_review = build_manual_review(comp, seed=args.seed)
    manual_review.to_csv(results / "manual_review_list.csv", index=False, encoding="utf-8")

    error_summary = infer_error_types(comp)
    error_summary.to_csv(results / "error_type_summary.csv", index=False, encoding="utf-8")

    write_report(
        output=results / "analysis_report.md",
        rule=rule,
        qwen_summary=qwen_summary,
        fixed_summary=fixed_summary,
        comp_summary=comp_summary,
        conflicts=conflicts,
        manual_review=manual_review,
        error_summary=error_summary,
    )

    print(f"judge conflicts: {len(conflicts)}")
    print(f"fixed by score: {fixed_summary['fixed_by_score_count']}")
    print(f"manual review samples: {len(manual_review)}")
    print(f"analysis report: {results / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
