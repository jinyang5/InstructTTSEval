import argparse
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


PITCH_RULES = {
    "low": ["低音", "低沉", "低声", "压低", "深沉"],
    "high": ["高音", "高亢", "尖细", "清亮", "明亮", "提高音调"],
    "medium": ["平稳", "自然", "中等音高"],
}
RATE_RULES = {
    "slow": ["慢", "缓慢", "放慢", "从容", "不急不慢"],
    "fast": ["快", "快速", "急促", "加快", "飞快", "慌张地"],
    "normal": ["正常", "自然", "平稳"],
}
ENERGY_RULES = {
    "soft": ["轻柔", "轻声", "小声", "柔和", "低声", "耳语"],
    "strong": ["大声", "响亮", "高能量", "有力", "强烈", "喊叫", "激动"],
    "normal": ["自然", "正常", "中等"],
}
EMOTION_RULES = {
    "happy": ["开心", "高兴", "快乐", "兴奋"],
    "sad": ["悲伤", "难过", "沮丧", "哭腔"],
    "angry": ["愤怒", "生气", "恼火"],
    "surprised": ["惊讶", "震惊"],
    "neutral": ["平静", "中性", "自然"],
}


def extract_label(text: str, rules: Dict[str, list]) -> Optional[str]:
    text = str(text)
    hits = []
    for label, keywords in rules.items():
        for kw in keywords:
            pos = text.find(kw)
            if pos >= 0:
                hits.append((pos, -len(kw), label))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def match(target: Optional[str], pred: str):
    if not target:
        return ""
    return int(str(pred) == target)


def main() -> None:
    parser = argparse.ArgumentParser(description="基于中文关键词的本地规则打分。")
    parser.add_argument("--metrics", default="InstructTTSEval_local/results/objective_metrics.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/rule_based_scores.csv")
    parser.add_argument("--failed_cases", default="InstructTTSEval_local/results/failed_cases.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.metrics, dtype=str).fillna("")
    rows = []
    failed = []
    for _, row in df.iterrows():
        item = row.to_dict()
        instruction = item.get("instruction", "")
        target_pitch = extract_label(instruction, PITCH_RULES)
        target_rate = extract_label(instruction, RATE_RULES)
        target_energy = extract_label(instruction, ENERGY_RULES)
        target_emotion = extract_label(instruction, EMOTION_RULES)

        pitch_match = match(target_pitch, item.get("pred_pitch_label", ""))
        rate_match = match(target_rate, item.get("pred_rate_label", ""))
        energy_match = match(target_energy, item.get("pred_energy_label", ""))
        scored = [v for v in (pitch_match, rate_match, energy_match) if v != ""]
        score = sum(scored) / len(scored) if scored else ""

        item.update(
            {
                "target_pitch": target_pitch or "",
                "target_rate": target_rate or "",
                "target_energy": target_energy or "",
                "target_emotion_keyword": target_emotion or "",
                "pitch_match": pitch_match,
                "rate_match": rate_match,
                "energy_match": energy_match,
                "controllability_score": score,
            }
        )
        rows.append(item)

        explicit_mismatch = any(v == 0 for v in (pitch_match, rate_match, energy_match))
        low_score = score != "" and float(score) < 0.5
        if explicit_mismatch or low_score or item.get("error"):
            failed.append(item)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8")
    pd.DataFrame(failed).to_csv(args.failed_cases, index=False, encoding="utf-8")
    print(f"Wrote scores to {args.output}")
    print(f"Wrote failed cases to {args.failed_cases}")


if __name__ == "__main__":
    main()
