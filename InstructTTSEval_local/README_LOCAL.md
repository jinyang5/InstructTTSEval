# InstructTTSEval Local Objective Pipeline

这个目录提供一个不依赖 Gemini API 的本地 TTS 评测流水线，用于先评估 Qwen3-TTS / VoiceDesign 在 InstructTTSEval 的 APS、DSD、RP 三类任务上的自然语言风格控制能力。

## 官方项目和本地扩展

- 官方项目入口：`README.md` 和 `eval/`。
- 官方评测脚本：`eval/gemini_eval.py`，依赖 Gemini API，并要求 `api_key`。
- 官方数据格式：一条 JSONL 记录包含外层 `id/text`，以及内层 `APS/DSD/RP` 三个对象，每个对象包含 `instruction` 和 `gen_path`。
- 本地扩展：`InstructTTSEval_local/`，不调用 Gemini，不要求 `GENAI_API_KEY`，先做 objective acoustic evaluation 和 rule-based score。

本地脚本会把官方格式展开为统一格式：

```json
{
  "id": "sample_id_APS",
  "source_id": "sample_id",
  "lang": "zh",
  "task": "APS",
  "text": "...",
  "instruction": "...",
  "reference_audio": "..."
}
```

如果你的数据字段名不同，请优先修改 `InstructTTSEval_local/scripts/common.py` 顶部的 `FIELD_MAP`。

## 1. 安装依赖

在官方 InstructTTSEval 项目根目录运行：

```bash
cd /root/autodl-tmp/InstructTTSEval
pip install -r InstructTTSEval_local/requirements_local.txt
```

`faster-whisper` 是可选依赖。默认不会强制安装，也不会阻塞客观评测。

Qwen3-TTS 建议另行安装为 editable package，或在生成脚本里传入 `--qwen_repo`：

```bash
cd /root/autodl-tmp/Qwen3-TTS
pip install -e .
```

## 2. 检查数据

```bash
cd /root/autodl-tmp/InstructTTSEval
python InstructTTSEval_local/scripts/01_inspect_dataset.py
```

如果数据不在默认位置，显式指定：

```bash
python InstructTTSEval_local/scripts/01_inspect_dataset.py \
  --dataset_root /path/to/InstructTTSEval
```

## 3. 抽取 60 条中文样本

```bash
python InstructTTSEval_local/scripts/02_prepare_subset.py \
  --lang zh \
  --num_per_task 20 \
  --output InstructTTSEval_local/data/zh_60.jsonl
```

如果当前只有英文示例数据，可以先用 `--lang en` 测试流程。

## 4. 生成 Qwen3-TTS 音频

```bash
python InstructTTSEval_local/scripts/03_generate_qwen3tts.py \
  --qwen_repo /root/autodl-tmp/Qwen3-TTS \
  --model_path /root/autodl-tmp/models/qwen3tts/VoiceDesign \
  --input InstructTTSEval_local/data/zh_60.jsonl \
  --output_dir InstructTTSEval_local/outputs/qwen3tts \
  --manifest InstructTTSEval_local/results/generation_manifest.csv
```

音频会保存到：

```text
InstructTTSEval_local/outputs/qwen3tts/{task}/{id}.wav
```

生成脚本支持断点续跑，已存在 wav 会跳过。

## 5. 计算 objective metrics

```bash
python InstructTTSEval_local/scripts/04_objective_eval.py \
  --manifest InstructTTSEval_local/results/generation_manifest.csv \
  --output InstructTTSEval_local/results/objective_metrics.csv
```

输出指标包括：

- pitch: `f0_mean`, `f0_median`, `f0_std`, `voiced_ratio`, `pred_pitch_label`
- speed/rate: `duration_sec`, `text_length`, `chars_per_sec`, `pred_rate_label`
- energy/volume: `rms_mean`, `rms_std`, `db_mean`, `pred_energy_label`
- silence/pause: `silence_ratio`, `num_pauses`, `avg_pause_duration`
- optional ASR: `cer`

如需启用 faster-whisper CER：

```bash
python InstructTTSEval_local/scripts/04_objective_eval.py \
  --manifest InstructTTSEval_local/results/generation_manifest.csv \
  --output InstructTTSEval_local/results/objective_metrics.csv \
  --asr_model small
```

## 6. 规则打分

```bash
python InstructTTSEval_local/scripts/05_rule_based_score.py \
  --metrics InstructTTSEval_local/results/objective_metrics.csv \
  --output InstructTTSEval_local/results/rule_based_scores.csv \
  --failed_cases InstructTTSEval_local/results/failed_cases.csv
```

规则打分会从中文 instruction 中抽取 pitch、rate、energy 和 emotion 关键词。当前 emotion 只抽取关键词，不做音频情感分类。

## 7. 汇总结果

```bash
python InstructTTSEval_local/scripts/06_summarize_results.py \
  --scores InstructTTSEval_local/results/rule_based_scores.csv \
  --output InstructTTSEval_local/results/summary.json
```

命令行会打印：

```text
APS score: xx.x
DSD score: xx.x
RP score: xx.x
Pitch acc: xx.x
Rate acc: xx.x
Energy acc: xx.x
Overall score: xx.x
```

## 8. 可选：Qwen2-Audio 本地 Judge

Qwen2-Audio 建议使用独立环境，避免影响 Qwen3-TTS 环境：

```bash
conda activate qwen-audio
python InstructTTSEval_local/scripts/07_qwen2audio_judge.py \
  --model_path E:/project/model/Qwen2-Audio-7B-Instruct \
  --manifest InstructTTSEval_local/results/generation_manifest.csv \
  --output InstructTTSEval_local/results/qwen2audio_judge_scores.csv
```

汇总 Qwen2-Audio judge 结果：

```bash
python InstructTTSEval_local/scripts/08_summarize_qwen2audio.py \
  --scores InstructTTSEval_local/results/qwen2audio_judge_scores.csv \
  --output InstructTTSEval_local/results/qwen2audio_summary.json
```

## 本地 Audio-LLM Judge 接口

预留接口在：

```text
InstructTTSEval_local/scripts/optional_local_audio_judge.py
```

当前返回：

```python
{"available": False, "consistency": None, "raw_response": ""}
```

主流程不会依赖它，后续可接入 Qwen2-Audio、Qwen2.5-Omni 或 Kimi-Audio。

## 9. 严格逐项 Qwen2-Audio Judge

普通 Qwen2-Audio 总体打分偏宽松，不能再用 `score >= 4` 直接修正 consistency。可以改用严格逐项 judge，让模型分别判断 gender、pitch、rate、volume_energy、age、clarity、fluency、accent、texture、emotion、tone、personality、role_play、dynamic_change。

建议在独立的 `qwen-audio` 环境运行：

```bash
conda activate qwen-audio
cd E:/project/InstructTTSEval

python InstructTTSEval_local/scripts/11_qwen2audio_strict_dimension_judge.py \
  --model_path E:/project/model/Qwen2-Audio-7B-Instruct \
  --manifest InstructTTSEval_local/results/generation_manifest.csv \
  --output InstructTTSEval_local/results/qwen2audio_dimension_judge.csv \
  --summary InstructTTSEval_local/results/qwen2audio_dimension_summary.json
```

输出：

```text
InstructTTSEval_local/results/qwen2audio_dimension_judge.csv
InstructTTSEval_local/results/qwen2audio_dimension_summary.json
```

`strict_consistency` 由代码重新计算，不完全相信模型输出：只统计 instruction 中出现的维度，`yes=1`、`unclear=0.5`、`no=0`，平均分达到 0.8 且没有关键维度为 `no` 才算通过。

## 10. Strict Judge Sanity Check

用于验证严格 judge 是否真的区分 matched / mismatched / contradictory instruction：

```bash
python InstructTTSEval_local/scripts/12_qwen2audio_strict_sanity_check.py \
  --model_path E:/project/model/Qwen2-Audio-7B-Instruct \
  --manifest InstructTTSEval_local/results/generation_manifest.csv \
  --matched_scores InstructTTSEval_local/results/qwen2audio_dimension_judge.csv \
  --output InstructTTSEval_local/results/qwen2audio_strict_sanity_check.csv \
  --summary InstructTTSEval_local/results/qwen2audio_strict_sanity_summary.json
```

输出：

```text
InstructTTSEval_local/results/qwen2audio_strict_sanity_check.csv
InstructTTSEval_local/results/qwen2audio_strict_sanity_summary.json
```

如果 mismatched consistency 没有明显低于 matched，说明 Qwen2-Audio 仍不适合作为最终 judge，只能作为人工复听前的辅助信号。
