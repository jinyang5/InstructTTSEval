import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


TASKS = ("APS", "DSD", "RP")

# Field names may differ across dataset versions. If auto-detection fails,
# edit this map first.
FIELD_MAP = {
    "id": ["id", "uid", "sample_id", "utt_id", "audio_id"],
    "lang": ["lang", "language", "locale"],
    "task": ["task", "task_type", "category", "subset"],
    "text": ["text", "content", "sentence", "utterance", "target_text", "tts_text"],
    "instruction": ["instruction", "style_instruction", "prompt", "instruct", "description"],
    "reference_audio": ["reference_audio", "ref_audio", "audio", "audio_path", "wav", "wav_path", "gen_path"],
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_dataset_roots() -> List[Path]:
    root = project_root()
    return [
        root,
        root / "data",
        root / "eval",
        root.parent / "InstructTTSEval",
    ]


def resolve_dataset_root(dataset_root: Optional[str]) -> Path:
    if dataset_root:
        return Path(dataset_root).expanduser().resolve()
    for candidate in default_dataset_roots():
        if candidate.exists():
            return candidate.resolve()
    return project_root().resolve()


def iter_data_files(root: Path) -> List[Path]:
    suffixes = {".json", ".jsonl", ".csv", ".parquet"}
    ignored_parts = {".git", "__pycache__", "outputs", "results"}
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if any(part in ignored_parts for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def _flatten_json_records(obj: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(obj, dict):
        for key in ("data", "samples", "examples", "items", "annotations"):
            if isinstance(obj.get(key), list):
                for item in obj[key]:
                    if isinstance(item, dict):
                        yield item
                return
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item


def read_records(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
        return records
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            return list(_flatten_json_records(json.load(f)))
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    return []


def get_first(sample: Dict[str, Any], field: str) -> Any:
    for key in FIELD_MAP.get(field, []):
        if key in sample and sample[key] not in (None, ""):
            return sample[key]
    lower = {str(k).lower(): k for k in sample.keys()}
    for key in FIELD_MAP.get(field, []):
        real_key = lower.get(key.lower())
        if real_key is not None and sample[real_key] not in (None, ""):
            return sample[real_key]
    return None


def infer_task(sample: Dict[str, Any], path: Optional[Path] = None) -> Optional[str]:
    value = get_first(sample, "task")
    haystacks = [str(value or "")]
    if path:
        haystacks.extend(path.parts)
    for text in haystacks:
        upper = text.upper()
        for task in TASKS:
            if re.search(rf"(^|[^A-Z]){task}([^A-Z]|$)", upper):
                return task
    return str(value).upper() if value else None


def infer_lang(sample: Dict[str, Any], path: Optional[Path] = None) -> Optional[str]:
    value = get_first(sample, "lang")
    if value:
        v = str(value).lower()
        if v in {"zh", "cn", "chinese", "zh-cn", "mandarin"}:
            return "zh"
        if v in {"en", "english"}:
            return "en"
        return v
    sid = str(get_first(sample, "id") or "").lower()
    if sid.startswith("zh"):
        return "zh"
    if sid.startswith("en"):
        return "en"
    if path:
        lower = " ".join(p.lower() for p in path.parts)
        if re.search(r"(^|[^a-z])(zh|chinese|zh-cn)([^a-z]|$)", lower):
            return "zh"
        if re.search(r"(^|[^a-z])(en|english)([^a-z]|$)", lower):
            return "en"
    return None


def normalize_sample(sample: Dict[str, Any], path: Optional[Path] = None, index: int = 0) -> Dict[str, Any]:
    sid = get_first(sample, "id") or f"{path.stem if path else 'sample'}_{index:06d}"
    return {
        "id": str(sid),
        "lang": infer_lang(sample, path) or "",
        "task": infer_task(sample, path) or "",
        "text": str(get_first(sample, "text") or ""),
        "instruction": str(get_first(sample, "instruction") or ""),
        "reference_audio": str(get_first(sample, "reference_audio") or ""),
    }


def expand_official_record(sample: Dict[str, Any], path: Optional[Path] = None, index: int = 0) -> List[Dict[str, Any]]:
    """Expand official InstructTTSEval records into one row per APS/DSD/RP task."""
    base_id = str(get_first(sample, "id") or f"{path.stem if path else 'sample'}_{index:06d}")
    text = str(get_first(sample, "text") or "")
    lang = infer_lang(sample, path) or ""
    reference_audio = get_first(sample, "reference_audio") or ""
    if isinstance(reference_audio, dict):
        reference_audio = reference_audio.get("path") or ""
    rows = []
    for task in TASKS:
        task_obj = sample.get(task)
        if isinstance(task_obj, dict):
            instruction = str(get_first(task_obj, "instruction") or "")
            task_reference_audio = str(get_first(task_obj, "reference_audio") or reference_audio)
        elif isinstance(task_obj, str):
            instruction = task_obj
            task_reference_audio = str(reference_audio)
        else:
            continue
        rows.append(
            {
                "id": f"{base_id}_{task}",
                "source_id": base_id,
                "lang": lang,
                "task": task,
                "text": text,
                "instruction": instruction,
                "reference_audio": task_reference_audio,
            }
        )
    return rows


def iter_normalized_samples(root: Path) -> Iterable[Dict[str, Any]]:
    for file in iter_data_files(root):
        try:
            records = read_records(file)
        except Exception as exc:
            print(f"[WARN] Failed to read {file}: {exc}")
            continue
        for idx, sample in enumerate(records):
            expanded = expand_official_record(sample, file, idx)
            if expanded:
                for row in expanded:
                    yield row
            else:
                yield normalize_sample(sample, file, idx)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_filename(value: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(value)).strip("_")
    return value[:160] or "sample"
