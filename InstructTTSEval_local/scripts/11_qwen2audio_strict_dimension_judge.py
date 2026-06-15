import argparse
import csv
import importlib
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


DIMENSIONS = [
    "gender",
    "pitch",
    "rate",
    "volume_energy",
    "age",
    "clarity",
    "fluency",
    "accent",
    "texture",
    "emotion",
    "tone",
    "personality",
    "role_play",
    "dynamic_change",
]

# For this strict judge, every mentioned dimension is treated as important.
CRITICAL_DIMENSIONS = set(DIMENSIONS)

DIMENSION_KEYWORDS = {
    "gender": ["性别", "男性", "女性", "男声", "女声", "男孩", "女孩", "先生", "女士"],
    "pitch": ["音高", "音调", "低沉", "低音", "高亢", "高音", "尖细", "明亮", "上扬", "拔高"],
    "rate": ["语速", "速度", "快速", "稍快", "急促", "缓慢", "放慢", "加快", "紧凑", "从容"],
    "volume_energy": ["音量", "能量", "大声", "洪亮", "响亮", "高声", "喊叫", "轻柔", "小声", "低声", "有力"],
    "age": ["年龄", "儿童", "少年", "青年", "青壮年", "中年", "老人", "老年"],
    "clarity": ["清晰度", "吐字", "发音", "清楚", "含糊"],
    "fluency": ["流畅度", "流畅", "停顿", "重复", "断续", "卡顿"],
    "accent": ["口音", "普通话", "方言", "粤语", "北方腔", "南方腔", "台湾腔", "港式"],
    "texture": ["音色", "质感", "沙哑", "明亮", "结实", "温暖", "厚重", "清亮", "磁性"],
    "emotion": ["情绪", "开心", "高兴", "悲伤", "难过", "愤怒", "生气", "激动", "平静", "惊讶", "不耐烦"],
    "tone": ["语调", "语气", "口吻", "强硬", "温柔", "敷衍", "命令", "请求", "疑问", "坚定"],
    "personality": ["性格", "个性", "急躁", "果决", "活泼", "沉稳", "控制欲", "亲切"],
    "role_play": ["角色", "扮演", "主持人", "讲故事", "播音员", "客服", "老师", "女孩", "老人", "男孩"],
    "dynamic_change": ["逐渐", "越来越", "递进", "升高", "降低", "攀升", "升级", "转为", "先", "随后", "最终", "结尾"],
}

DIMENSION_CATEGORIES = {
    "gender": {
        "male": ["男性", "男声", "男孩", "male", "man", "boy"],
        "female": ["女性", "女声", "女孩", "female", "woman", "girl"],
    },
    "pitch": {
        "low": ["低沉", "低音", "压低", "深沉", "low", "deep"],
        "high": ["高亢", "高音", "尖细", "清亮", "明亮", "上扬", "拔高", "high", "bright"],
        "medium": ["中等", "自然", "平稳", "medium", "normal"],
    },
    "rate": {
        "slow": ["慢", "缓慢", "放慢", "从容", "slow"],
        "fast": ["快", "快速", "急促", "加快", "飞快", "紧凑", "fast", "urgent"],
        "normal": ["正常", "自然", "平稳", "normal"],
    },
    "volume_energy": {
        "soft": ["轻柔", "轻声", "小声", "柔和", "低声", "耳语", "soft", "quiet"],
        "strong": ["大声", "洪亮", "响亮", "高声", "高能量", "有力", "强烈", "喊叫", "loud", "strong"],
        "normal": ["正常", "自然", "中等", "normal"],
    },
    "age": {
        "child": ["儿童", "孩子", "小孩", "child"],
        "young": ["少年", "青年", "青壮年", "年轻", "youth", "young"],
        "middle": ["中年", "middle"],
        "old": ["老人", "老年", "年迈", "old", "elder"],
    },
    "clarity": {
        "clear": ["清晰", "吐字清晰", "发音准确", "clear"],
        "unclear": ["含糊", "不清", "unclear"],
    },
    "fluency": {
        "fluent": ["流畅", "无明显停顿", "smooth", "fluent"],
        "disfluent": ["停顿", "重复", "断续", "卡顿", "pause", "repeat"],
    },
    "accent": {
        "mandarin": ["标准普通话", "普通话", "mandarin"],
        "northern": ["北方腔", "northern"],
        "cantonese": ["粤语", "cantonese"],
        "dialect": ["方言", "dialect"],
    },
    "emotion": {
        "happy": ["开心", "高兴", "快乐", "兴奋", "happy", "excited"],
        "sad": ["悲伤", "难过", "沮丧", "sad"],
        "angry": ["愤怒", "生气", "恼火", "angry"],
        "surprised": ["惊讶", "震惊", "surprised"],
        "calm": ["平静", "中性", "自然", "calm", "neutral"],
        "impatient": ["不耐烦", "急躁", "impatient"],
    },
    "tone": {
        "commanding": ["强硬", "命令", "果断", "command", "authoritative"],
        "gentle": ["温柔", "轻柔", "gentle"],
        "urgent": ["急切", "催促", "urgent"],
        "calm": ["平静", "calm"],
    },
    "personality": {
        "impatient": ["急躁", "不耐烦", "impatient"],
        "assertive": ["果决", "控制欲", "assertive"],
        "calm": ["沉稳", "平静", "calm"],
        "lively": ["活泼", "lively"],
    },
    "role_play": {
        "host": ["主持人", "host"],
        "storyteller": ["讲故事", "story"],
        "teacher": ["老师", "teacher"],
        "girl": ["女孩", "girl"],
        "boy": ["男孩", "boy"],
        "elder": ["老人", "elder", "old"],
    },
    "dynamic_change": {
        "change": ["逐渐", "越来越", "递进", "攀升", "升级", "转为", "最终", "变化", "change", "dynamic", "true"],
        "flat": ["没有变化", "平稳", "no change", "false", "none"],
    },
}

STRICT_PROMPT = """你是严格的语音风格评测员。
只根据音频本身判断是否符合 instruction。
不要因为文本内容一致或语音自然就判符合。

如果 instruction 要求：
- 稍快 / 急促 / 逐渐加快，但音频听起来普通或没有变化，应判 rate 或 dynamic_change 为 no。
- 洪亮 / 高能量 / 喊叫，但音频音量平稳，应判 volume_energy 为 no。
- 粤语口音 / 方言口音，但音频是标准普通话，应判 accent 为 no。
- 角色扮演，如女孩急切请求、主持人、老人讲故事，如果声音角色感不明显，应判 role_play 为 no。
- 情绪递进 / 声音越来越高 / 逐渐激动，如果没有时间变化，应判 dynamic_change 为 no。

朗读文本：
{text}

风格要求 instruction：
{instruction}

请严格逐项判断以下维度：
gender, pitch, rate, volume_energy, age, clarity, fluency, accent, texture, emotion, tone, personality, role_play, dynamic_change

mentioned 表示 instruction 是否明确或隐含要求该维度。
match 只能是 yes/no/unclear。
只有 mentioned=true 的维度会参与最终计算。

请只输出严格 JSON，不要输出 markdown，不要输出额外解释：
{{
  "dimensions": {{
    "gender": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "pitch": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "rate": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "volume_energy": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "age": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "clarity": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "fluency": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "accent": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "texture": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "emotion": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "tone": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "personality": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "role_play": {{"mentioned": false, "match": "unclear", "evidence": ""}},
    "dynamic_change": {{"mentioned": false, "match": "unclear", "evidence": ""}}
  }},
  "missing_or_wrong_attributes": [],
  "strict_consistency": false,
  "strict_score_1_5": 1,
  "reason": ""
}}
"""

STRICT_PROMPT = """你是严格的语音风格评测员。请听音频，并逐项判断音频风格是否符合 instruction。

重要规则：
1. 只根据音频本身判断，不要因为朗读文本正确或声音自然就判符合。
2. 不要照抄输出格式示例；每个 match 必须是你听完音频后的判断。
3. 如果 instruction 中有“性别/音高/语速/音量/年龄/清晰度/流畅度/口音/音色质感/情绪/语调/性格”等字段，对应维度 mentioned 必须为 true。
4. 对 mentioned=true 的维度，优先判断 yes 或 no；只有音频证据确实无法判断时才用 unclear。
5. 如果要求稍快/急促/逐渐加快，但音频普通或没有变化，rate 或 dynamic_change 判 no。
6. 如果要求洪亮/高能量/喊叫，但音量平稳，volume_energy 判 no。
7. 如果要求粤语口音/方言口音，但音频是标准普通话，accent 判 no。
8. 如果要求角色扮演但角色感不明显，role_play 判 no。
9. 如果要求情绪递进/声音越来越高/逐渐激动但没有时间变化，dynamic_change 判 no。

朗读文本：
{text}

instruction：
{instruction}

必须只输出一个 JSON 对象，不能输出 markdown。JSON 顶层字段必须包括：
- dimensions: 包含 gender, pitch, rate, volume_energy, age, clarity, fluency, accent, texture, emotion, tone, personality, role_play, dynamic_change
- missing_or_wrong_attributes
- strict_consistency
- strict_score_1_5
- reason

每个 dimensions 里的对象必须是：
{{"mentioned": true/false, "match": "yes/no/unclear", "evidence": "一句中文证据"}}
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


def normalize_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "是"}


def normalize_match(value: str) -> str:
    value = str(value).strip().lower()
    if value in {"yes", "no", "unclear"}:
        return value
    if value in {"是", "符合", "一致"}:
        return "yes"
    if value in {"否", "不符合", "不一致"}:
        return "no"
    return "unclear"


def normalize_dimensions(parsed: Dict) -> Dict[str, Dict[str, object]]:
    dims = parsed.get("dimensions", {}) if isinstance(parsed, dict) else {}
    out = {}
    for dim in DIMENSIONS:
        item = dims.get(dim, {}) if isinstance(dims, dict) else {}
        if not isinstance(item, dict):
            item = {}
        out[dim] = {
            "mentioned": normalize_bool(item.get("mentioned", False)),
            "match": normalize_match(item.get("match", "unclear")),
            "evidence": str(item.get("evidence", "")),
        }
    return out


def infer_mentioned_dimensions(instruction: str) -> Dict[str, bool]:
    """用 instruction 文本推断哪些维度被要求，避免模型复制模板全写 false。"""
    return {
        dim: any(keyword in instruction for keyword in keywords)
        for dim, keywords in DIMENSION_KEYWORDS.items()
    }


def apply_instruction_mentions(dims: Dict[str, Dict[str, object]], instruction: str) -> Dict[str, Dict[str, object]]:
    inferred = infer_mentioned_dimensions(instruction)
    for dim, is_mentioned in inferred.items():
        if is_mentioned:
            dims[dim]["mentioned"] = True
            if not dims[dim].get("evidence"):
                dims[dim]["evidence"] = "instruction 明确或隐含要求该维度，音频匹配由 match 字段判断。"
    return dims


def categories_in_text(dim: str, text: str) -> List[str]:
    text = str(text).lower()
    found = []
    for category, keywords in DIMENSION_CATEGORIES.get(dim, {}).items():
        if any(keyword.lower() in text for keyword in keywords):
            found.append(category)
    return found


def match_attribute_label(dim: str, label: object, instruction: str) -> str:
    label_text = str(label).strip()
    if not label_text:
        return "unclear"
    low = label_text.lower()
    if low in {"none", "no", "false", "not expressed", "无", "没有", "不明显"}:
        return "no"
    target = categories_in_text(dim, instruction)
    heard = categories_in_text(dim, label_text)
    if not target:
        return "unclear"
    if heard and set(target).intersection(heard):
        return "yes"
    if heard and not set(target).intersection(heard):
        return "no"
    return "unclear"


def apply_attribute_label_matches(
    dims: Dict[str, Dict[str, object]], parsed: Dict, instruction: str
) -> Dict[str, Dict[str, object]]:
    raw_dims = parsed.get("dimensions", {}) if isinstance(parsed, dict) else {}
    if not isinstance(raw_dims, dict):
        return dims
    for dim in DIMENSIONS:
        raw_item = raw_dims.get(dim)
        if isinstance(raw_item, dict):
            continue
        if raw_item is None or not dims[dim]["mentioned"]:
            continue
        match = match_attribute_label(dim, raw_item, instruction)
        dims[dim]["match"] = match
        dims[dim]["evidence"] = str(raw_item)
    return dims


def compute_strict(dims: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    values = []
    critical_no = []
    missing_or_wrong = []
    for dim, item in dims.items():
        if not item["mentioned"]:
            continue
        match = item["match"]
        if match == "yes":
            values.append(1.0)
        elif match == "unclear":
            values.append(0.5)
            missing_or_wrong.append(dim)
        else:
            values.append(0.0)
            missing_or_wrong.append(dim)
            if dim in CRITICAL_DIMENSIONS:
                critical_no.append(dim)

    dimension_score = sum(values) / len(values) if values else 0.0
    strict_consistency = bool(dimension_score >= 0.8 and not critical_no)
    strict_score = max(1, min(5, round(1 + 4 * dimension_score)))
    return {
        "dimension_score": dimension_score,
        "strict_consistency": strict_consistency,
        "strict_score_1_5": strict_score,
        "missing_or_wrong_attributes": missing_or_wrong,
        "critical_no_attributes": critical_no,
        "mentioned_count": len(values),
    }


def strict_judge_one(model, processor, audio_path: str, text: str, instruction: str, max_new_tokens: int) -> Dict[str, object]:
    prompt = STRICT_PROMPT.format(text=text, instruction=instruction)
    conversation = [
        {"role": "system", "content": "你是严格、保守、只输出 JSON 的语音风格评测员。"},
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
    dims = normalize_dimensions(parsed)
    dims = apply_instruction_mentions(dims, instruction)
    dims = apply_attribute_label_matches(dims, parsed, instruction)
    computed = compute_strict(dims)
    return {
        "dimensions": dims,
        "raw_response": raw,
        "model_reason": str(parsed.get("reason", "")) if isinstance(parsed, dict) else "",
        **computed,
    }


def resolve_audio_path(audio_path: str, manifest_path: Path) -> str:
    """把 manifest 里的相对音频路径解析成可读取的真实路径。"""
    path = Path(audio_path)
    if path.is_absolute() and path.exists():
        return str(path)

    candidates = [
        Path.cwd() / path,
        manifest_path.parent / path,
        manifest_path.parent.parent / path,
        manifest_path.parent.parent.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(path)


def flatten_result(base: Dict[str, object], result: Dict[str, object]) -> Dict[str, object]:
    row = dict(base)
    dims = result.get("dimensions", {})
    for dim in DIMENSIONS:
        item = dims.get(dim, {})
        row[f"{dim}_mentioned"] = item.get("mentioned", False)
        row[f"{dim}_match"] = item.get("match", "unclear")
        row[f"{dim}_evidence"] = item.get("evidence", "")
    row["mentioned_count"] = result.get("mentioned_count", 0)
    row["dimension_score"] = result.get("dimension_score", 0.0)
    row["strict_consistency"] = result.get("strict_consistency", False)
    row["strict_score_1_5"] = result.get("strict_score_1_5", 1)
    row["missing_or_wrong_attributes"] = json.dumps(result.get("missing_or_wrong_attributes", []), ensure_ascii=False)
    row["critical_no_attributes"] = json.dumps(result.get("critical_no_attributes", []), ensure_ascii=False)
    row["model_reason"] = result.get("model_reason", "")
    row["raw_response"] = result.get("raw_response", "")
    return row


def make_error_row(base: Dict[str, object], exc: Exception) -> Dict[str, object]:
    row = dict(base)
    row.update(
        {
            "mentioned_count": 0,
            "dimension_score": "",
            "strict_consistency": "",
            "strict_score_1_5": "",
            "missing_or_wrong_attributes": "",
            "critical_no_attributes": "",
            "model_reason": "",
            "raw_response": traceback.format_exc(),
            "error": f"{type(exc).__name__}: {exc}",
        }
    )
    for dim in DIMENSIONS:
        row[f"{dim}_mentioned"] = ""
        row[f"{dim}_match"] = ""
        row[f"{dim}_evidence"] = ""
    return row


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
        "mentioned_count",
        "dimension_score",
        "strict_consistency",
        "strict_score_1_5",
        "missing_or_wrong_attributes",
        "critical_no_attributes",
        "model_reason",
        "raw_response",
        "error",
    ]
    for dim in DIMENSIONS:
        fields.extend([f"{dim}_mentioned", f"{dim}_match", f"{dim}_evidence"])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict[str, object]]) -> Dict:
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    for column in ["task", "strict_consistency", "error"]:
        if column not in df.columns:
            df[column] = ""
    df["strict_bool"] = df["strict_consistency"].astype(str).str.lower().map({"true": 1, "false": 0})
    summary = {
        "total_samples": int(len(df)),
        "errors": int(df["error"].astype(str).replace("", pd.NA).notna().sum()),
        "overall_strict_consistency": float(df["strict_bool"].mean()),
        "by_task": {},
        "dimension_match_rate": {},
        "dimension_failure_rate": {},
    }
    for task, group in df.groupby("task"):
        summary["by_task"][task] = {
            "samples": int(len(group)),
            "strict_consistency": float(group["strict_bool"].mean()),
            "avg_dimension_score": float(pd.to_numeric(group["dimension_score"], errors="coerce").mean()),
        }

    for dim in DIMENSIONS:
        mentioned = df[df[f"{dim}_mentioned"].astype(str).str.lower() == "true"]
        if len(mentioned) == 0:
            summary["dimension_match_rate"][dim] = None
            summary["dimension_failure_rate"][dim] = None
            continue
        matches = mentioned[f"{dim}_match"].astype(str).str.lower()
        summary["dimension_match_rate"][dim] = float((matches == "yes").mean())
        summary["dimension_failure_rate"][dim] = float((matches == "no").mean())

    failures = {
        dim: rate
        for dim, rate in summary["dimension_failure_rate"].items()
        if rate is not None
    }
    summary["easiest_failure_dimensions"] = sorted(failures.items(), key=lambda x: x[1], reverse=True)
    summary["role_play_failure_rate"] = summary["dimension_failure_rate"].get("role_play")
    summary["dynamic_change_failure_rate"] = summary["dimension_failure_rate"].get("dynamic_change")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict dimension-wise Qwen2-Audio judge.")
    parser.add_argument("--model_path", default="E:/project/model/Qwen2-Audio-7B-Instruct")
    parser.add_argument("--manifest", default="InstructTTSEval_local/results/generation_manifest.csv")
    parser.add_argument("--output", default="InstructTTSEval_local/results/qwen2audio_dimension_judge.csv")
    parser.add_argument("--summary", default="InstructTTSEval_local/results/qwen2audio_dimension_summary.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=900)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    if args.limit and args.limit > 0:
        manifest = manifest.head(args.limit)

    output_path = Path(args.output)
    existing = read_existing(output_path)
    rows: List[Dict[str, object]] = list(existing.values())
    done = set(existing.keys())

    model, processor = load_model(args.model_path, args.dtype)

    for _, src in tqdm(manifest.iterrows(), total=len(manifest), desc="Strict dimension judge"):
        item = src.to_dict()
        sid = item.get("id", "")
        if sid in done and not existing[sid].get("error"):
            continue
        base = {
            "id": sid,
            "source_id": item.get("source_id", ""),
            "lang": item.get("lang", ""),
            "task": item.get("task", ""),
            "text": item.get("text", ""),
            "instruction": item.get("instruction", ""),
            "audio_path": item.get("audio_path", ""),
            "error": "",
        }
        try:
            result = strict_judge_one(
                model=model,
                processor=processor,
                audio_path=resolve_audio_path(base["audio_path"], Path(args.manifest)),
                text=base["text"],
                instruction=base["instruction"],
                max_new_tokens=args.max_new_tokens,
            )
            row = flatten_result(base, result)
        except Exception as exc:
            row = make_error_row(base, exc)
        if sid in done:
            rows = [row if r.get("id") == sid else r for r in rows]
        else:
            rows.append(row)
            done.add(sid)
        write_rows(output_path, rows)

    summary = summarize(rows)
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
