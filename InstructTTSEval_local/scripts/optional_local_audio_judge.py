import json
import re
import ast
from typing import Any, Dict, Optional


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a model response."""
    if not text:
        return None
    text = text.strip()
    if '\\"' in text:
        text = text.replace('\\"', '"')
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    try:
        normalized = re.sub(r"\btrue\b", "True", text, flags=re.IGNORECASE)
        normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bnull\b", "None", normalized, flags=re.IGNORECASE)
        value = ast.literal_eval(normalized)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    try:
        normalized = re.sub(r"\btrue\b", "True", match.group(0), flags=re.IGNORECASE)
        normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bnull\b", "None", normalized, flags=re.IGNORECASE)
        value = ast.literal_eval(normalized)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def judge_with_local_audio_llm(audio_path: str, instruction: str) -> dict:
    """
    Future interface for local audio LLM judges such as Qwen2-Audio,
    Qwen2.5-Omni, or Kimi-Audio.

    The main pipeline does not depend on this placeholder. Use
    07_qwen2audio_judge.py for the concrete Qwen2-Audio implementation.
    """
    return {"available": False, "consistency": None, "raw_response": ""}
