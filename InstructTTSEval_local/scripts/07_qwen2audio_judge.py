import argparse
import csv
import json
import traceback
from pathlib import Path
from typing import Dict, List

import librosa
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from optional_local_audio_judge import extract_json_object


JUDGE_PROMPT = """你是一个严格的中文 TTS 风格一致性评测员。
请听给定语音，并判断它是否符合风格要求。

评测重点：
1. 音高/音调是否符合要求。
2. 语速/节奏是否符合要求。
3. 音量/力度是否符合要求。
4. 情绪、语气、角色感是否符合要求。
5. 不要因为文本内容正确就给高分，重点判断声音风格。

朗读文本：
{text}

风格要求：
{instruction}

请只输出 JSON，不要输出额外解释：
{{
  "score": 1到5的整数,
  "consistent": true或false,
  "reason": "一句中文理由"
}}
"""


def load_model(model_path: str, dtype: str):
    processor = AutoProcessor.from_pretrained(model_path)
    torch_dtype = getattr(torch, dtype) if dtype else torch.float16
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch_dtype,
    )
    model.eval()
    return model, processor


def model_input_device(model) -> str:
    for _, param in model.named_parameters():
        if param.device.type != "meta":
            return str(param.device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def judge_one(model, processor, audio_path: str, text: str, instruction: str, max_new_tokens: int) -> Dict[str, object]:
    prompt = JUDGE_PROMPT.format(text=text, instruction=instruction)
    conversation = [
        {"role": "system", "content": "你是一个严格、稳定、只输出 JSON 的音频评测助手。"},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    chat_text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audio, _ = librosa.load(audio_path, sr=processor.feature_extractor.sampling_rate, mono=True)
    inputs = processor(
        text=chat_text,
        audio=[audio],
        sampling_rate=processor.feature_extractor.sampling_rate,
        return_tensors="pt",
        padding=True,
    )

    device = model_input_device(model)
    inputs["input_ids"] = inputs["input_ids"].to(device)
    if "attention_mask" in inputs:
        inputs["attention_mask"] = inputs["attention_mask"].to(device)

    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated = generated[:, inputs["input_ids"].size(1):]
    raw = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    parsed = extract_json_object(raw) or {}

    score = parsed.get("score", "")
    try:
        score = int(score)
    except Exception:
        score = ""
    if isinstance(score, int):
        score = max(1, min(5, score))

    consistent = parsed.get("consistent", "")
    if isinstance(consistent, str):
        low = consistent.strip().lower()
        if low in {"true", "yes", "1", "是", "一致"}:
            consistent = True
        elif low in {"false", "no", "0", "否", "不一致"}:
            consistent = False
        else:
            consistent = ""

    return {
        "qwen2audio_score": score,
        "qwen2audio_consistent": consistent,
        "qwen2audio_reason": parsed.get("reason", ""),
        "qwen2audio_raw_response": raw,
    }


def read_existing(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f) if row.get("id")}


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "source_id",
        "lang",
        "task",
        "text",
        "instruction",
        "audio_path",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Use local Qwen2-Audio as an audio LLM judge for generated TTS wavs.")
    parser.add_argument("--model_path", default="E:/project/model/Qwen2-Audio-7B-Instruct")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/qwen2audio_judge_scores.csv")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of samples for smoke test.")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    if args.limit and args.limit > 0:
        manifest = manifest.head(args.limit)

    output_path = Path(args.output)
    existing = read_existing(output_path)
    rows: List[Dict[str, object]] = list(existing.values())
    done_ids = set(existing.keys())

    model, processor = load_model(args.model_path, args.dtype)

    for _, src in tqdm(manifest.iterrows(), total=len(manifest), desc="Qwen2-Audio judge"):
        item = src.to_dict()
        sid = item.get("id", "")
        audio_path = item.get("audio_path", "")
        if sid in done_ids and not existing[sid].get("error"):
            continue

        row = {
            "id": sid,
            "source_id": item.get("source_id", ""),
            "lang": item.get("lang", ""),
            "task": item.get("task", ""),
            "text": item.get("text", ""),
            "instruction": item.get("instruction", ""),
            "audio_path": audio_path,
            "qwen2audio_score": "",
            "qwen2audio_consistent": "",
            "qwen2audio_reason": "",
            "qwen2audio_raw_response": "",
            "error": "",
        }
        try:
            if not audio_path or not Path(audio_path).exists():
                raise FileNotFoundError(audio_path)
            result = judge_one(
                model=model,
                processor=processor,
                audio_path=audio_path,
                text=row["text"],
                instruction=row["instruction"],
                max_new_tokens=args.max_new_tokens,
            )
            row.update(result)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["qwen2audio_raw_response"] = traceback.format_exc()

        if sid in done_ids:
            rows = [row if r.get("id") == sid else r for r in rows]
        else:
            rows.append(row)
            done_ids.add(sid)
        write_rows(output_path, rows)

    print(f"Wrote Qwen2-Audio judge scores to {output_path}")


if __name__ == "__main__":
    main()
