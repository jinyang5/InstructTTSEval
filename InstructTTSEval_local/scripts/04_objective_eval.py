import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


# 阈值集中放在这里，后续可按开发集或人工标注重新校准。
F0_LOW_HZ = 145.0
F0_HIGH_HZ = 230.0
RATE_SLOW_CPS = 3.0
RATE_FAST_CPS = 5.8
ENERGY_SOFT_DB = -32.0
ENERGY_STRONG_DB = -22.0
TOP_DB_FOR_SILENCE = 35
MIN_PAUSE_SEC = 0.20


def text_length(text: str, lang: str) -> int:
    # 中文以非空白字符数作为语速分母；其他语言粗略按词数回退。
    if str(lang).lower().startswith("zh"):
        return len(re.findall(r"\S", str(text)))
    words = re.findall(r"\w+", str(text))
    return len(words) if words else len(str(text).strip())


def label_pitch(f0_median: float) -> str:
    if math.isnan(f0_median):
        return ""
    if f0_median < F0_LOW_HZ:
        return "low"
    if f0_median > F0_HIGH_HZ:
        return "high"
    return "medium"


def label_rate(chars_per_sec: float) -> str:
    if math.isnan(chars_per_sec):
        return ""
    if chars_per_sec < RATE_SLOW_CPS:
        return "slow"
    if chars_per_sec > RATE_FAST_CPS:
        return "fast"
    return "normal"


def label_energy(db_mean: float) -> str:
    if math.isnan(db_mean):
        return ""
    if db_mean < ENERGY_SOFT_DB:
        return "soft"
    if db_mean > ENERGY_STRONG_DB:
        return "strong"
    return "normal"


def compute_pauses(y: np.ndarray, sr: int, duration: float) -> Dict[str, float]:
    # librosa.effects.split 返回非静音区间；其间隔视为停顿。
    intervals = librosa.effects.split(y, top_db=TOP_DB_FOR_SILENCE)
    if len(intervals) == 0:
        return {"silence_ratio": 1.0, "num_pauses": 1, "avg_pause_duration": duration}
    non_silence = sum((end - start) / sr for start, end in intervals)
    pauses = []
    prev_end = 0
    for start, end in intervals:
        gap = (start - prev_end) / sr
        if gap >= MIN_PAUSE_SEC:
            pauses.append(gap)
        prev_end = end
    tail = (len(y) - prev_end) / sr
    if tail >= MIN_PAUSE_SEC:
        pauses.append(tail)
    silence_ratio = max(0.0, min(1.0, 1.0 - non_silence / max(duration, 1e-6)))
    return {
        "silence_ratio": silence_ratio,
        "num_pauses": len(pauses),
        "avg_pause_duration": float(np.mean(pauses)) if pauses else 0.0,
    }


def try_asr_cer(audio_path: str, text: str, model_name: Optional[str]) -> Optional[float]:
    if not model_name:
        return None
    try:
        from faster_whisper import WhisperModel
        from jiwer import cer
    except Exception:
        return None
    try:
        model = WhisperModel(model_name, device="auto", compute_type="auto")
        segments, _ = model.transcribe(audio_path, language="zh")
        hypothesis = "".join(seg.text for seg in segments)
        return float(cer(str(text), hypothesis))
    except Exception:
        return None


def compute_metrics(row: Dict[str, str], asr_model: Optional[str]) -> Dict[str, object]:
    audio_path = row.get("audio_path", "")
    out: Dict[str, object] = dict(row)
    out["error"] = row.get("error", "")
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        if y.size == 0:
            raise ValueError("empty audio")
        duration = float(librosa.get_duration(y=y, sr=sr))

        # F0 反映音高控制；pyin 只统计有声帧。
        f0, _, voiced_prob = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr)
        voiced = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        f0_mean = float(np.mean(voiced)) if voiced.size else np.nan
        f0_median = float(np.median(voiced)) if voiced.size else np.nan
        f0_std = float(np.std(voiced)) if voiced.size else np.nan
        voiced_ratio = float(np.mean(~np.isnan(f0))) if f0 is not None and len(f0) else 0.0

        # 语速使用字符数 / 音频时长，中文场景下比词数更稳定。
        tlen = text_length(row.get("text", ""), row.get("lang", ""))
        cps = float(tlen / max(duration, 1e-6))

        # RMS/db 反映音量或能量控制。
        rms = librosa.feature.rms(y=y)[0]
        rms_mean = float(np.mean(rms)) if rms.size else np.nan
        rms_std = float(np.std(rms)) if rms.size else np.nan
        db = librosa.amplitude_to_db(rms, ref=1.0)
        db_mean = float(np.mean(db)) if db.size else np.nan
        pause = compute_pauses(y, sr, duration)

        out.update(
            {
                "duration_sec": duration,
                "f0_mean": f0_mean,
                "f0_median": f0_median,
                "f0_std": f0_std,
                "voiced_ratio": voiced_ratio,
                "pred_pitch_label": label_pitch(f0_median),
                "text_length": tlen,
                "chars_per_sec": cps,
                "pred_rate_label": label_rate(cps),
                "rms_mean": rms_mean,
                "rms_std": rms_std,
                "db_mean": db_mean,
                "pred_energy_label": label_energy(db_mean),
                "cer": try_asr_cer(audio_path, row.get("text", ""), asr_model),
                **pause,
            }
        )
    except Exception as exc:
        out["error"] = str(exc)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="本地客观声学评测，不依赖 Gemini。")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/objective_metrics.csv")
    parser.add_argument("--asr_model", default="", help="可选 faster-whisper 模型名；留空则跳过 CER。")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    output_path = Path(args.output)
    done = {}
    if output_path.exists():
        existing = pd.read_csv(output_path, dtype=str).fillna("")
        done = {row["id"]: row.to_dict() for _, row in existing.iterrows() if row.get("id")}

    rows: List[Dict[str, object]] = list(done.values())
    seen = set(done.keys())
    for _, src in tqdm(manifest.iterrows(), total=len(manifest), desc="Objective eval"):
        row = src.to_dict()
        if row.get("id") in seen and row.get("audio_path") and Path(row["audio_path"]).exists():
            continue
        metrics = compute_metrics(row, args.asr_model or None)
        rows = [metrics if r.get("id") == metrics.get("id") else r for r in rows] if metrics.get("id") in seen else rows + [metrics]
        seen.add(str(metrics.get("id")))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")

    print(f"Wrote metrics to {output_path}")


if __name__ == "__main__":
    main()
