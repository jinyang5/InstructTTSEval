import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import soundfile as sf
from tqdm import tqdm

from common import read_jsonl, safe_filename


LANGUAGE_MAP = {
    "zh": "Chinese",
    "cn": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "ko": "Korean",
}


def build_prompt(instruction: str, text: str) -> str:
    return f"请根据以下风格要求朗读文本。\n风格要求：{instruction}\n朗读文本：{text}"


def add_qwen_repo_to_path(qwen_repo: str) -> None:
    if not qwen_repo:
        return
    repo = Path(qwen_repo).expanduser().resolve()
    if repo.exists() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def load_model(model_path: str, device: str, dtype: str, attn_implementation: str, qwen_repo: str):
    add_qwen_repo_to_path(qwen_repo)
    import torch
    from qwen_tts import Qwen3TTSModel

    torch_dtype = getattr(torch, dtype)
    kwargs = {"device_map": device, "dtype": torch_dtype}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    return Qwen3TTSModel.from_pretrained(model_path, **kwargs)


def generate_one(model, item: Dict[str, str], output_path: Path, max_new_tokens: int = 2048) -> None:
    # Reuse the existing Qwen3-TTS VoiceDesign API. If your local branch changes
    # this API, adapt only this function.
    language = LANGUAGE_MAP.get(str(item.get("lang", "")).lower(), "Auto")
    prompt_instruction = build_prompt(item.get("instruction", ""), item.get("text", ""))
    wavs, sr = model.generate_voice_design(
        text=item.get("text", ""),
        language=language,
        instruct=prompt_instruction,
        max_new_tokens=max_new_tokens,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), wavs[0], sr)


def read_existing_manifest(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f) if row.get("id")}


def write_manifest(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "source_id", "lang", "task", "text", "instruction", "audio_path", "error"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation wavs with local Qwen3-TTS / VoiceDesign.")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/qwen3tts/VoiceDesign")
    parser.add_argument("--qwen_repo", default="../Qwen3-TTS-main", help="Path to local Qwen3-TTS repo for importing qwen_tts.")
    parser.add_argument("--input", default="InstructTTSEval_local/data/zh_60.jsonl")
    parser.add_argument("--output_dir", default="InstructTTSEval_local/outputs/qwen3tts")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn_implementation", default="")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    args = parser.parse_args()

    if args.batch_size != 1:
        print("[WARN] Current script generates one item at a time for stable resume behavior.")

    items = read_jsonl(Path(args.input))
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest)
    existing = read_existing_manifest(manifest_path)
    rows = list(existing.values())
    row_ids = {row["id"] for row in rows}

    model = load_model(args.model_path, args.device, args.dtype, args.attn_implementation, args.qwen_repo)

    for item in tqdm(items, desc="Generating"):
        sid = safe_filename(item["id"])
        audio_path = output_dir / item["task"] / f"{sid}.wav"
        row = {
            "id": item["id"],
            "source_id": item.get("source_id", ""),
            "lang": item.get("lang", ""),
            "task": item.get("task", ""),
            "text": item.get("text", ""),
            "instruction": item.get("instruction", ""),
            "audio_path": str(audio_path),
            "error": "",
        }
        if audio_path.exists() and audio_path.stat().st_size > 0:
            if item["id"] not in row_ids:
                rows.append(row)
                row_ids.add(item["id"])
                write_manifest(manifest_path, rows)
            continue
        try:
            generate_one(model, item, audio_path, args.max_new_tokens)
        except Exception as exc:
            row["error"] = str(exc)
        if item["id"] not in row_ids:
            rows.append(row)
            row_ids.add(item["id"])
        else:
            rows = [row if r["id"] == item["id"] else r for r in rows]
        write_manifest(manifest_path, rows)

    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
