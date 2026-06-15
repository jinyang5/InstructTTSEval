# Local InstructTTSEval Analysis Report

## Overall
- Total samples: 60
- Generation: 60/60 completed, no generation errors in the current manifest.
- Rule-based valid samples: 44
- Rule-based overall controllability score: 42.4%

## Rule-Based Results
- APS: 40.8%
- DSD: 50.9%
- RP: 22.2%

## Qwen2-Audio Original Results
- Overall consistency: 80.0%
- Overall avg score: 4.90 / 5
- APS: consistency 85.0%, avg score 5.00
- DSD: consistency 90.0%, avg score 4.90
- RP: consistency 65.0%, avg score 4.80

## Qwen2-Audio Fixed Results
- Overall fixed consistency: 96.7%
- Original vs fixed delta: 16.7%
- Samples corrected by score rule: 10
- APS: original 85.0%, fixed 100.0%, delta 15.0%
- DSD: original 90.0%, fixed 100.0%, delta 10.0%
- RP: original 65.0%, fixed 90.0%, delta 25.0%

## APS / DSD / RP Comparison
- APS: fixed consistency 100.0%
- DSD: fixed consistency 100.0%
- RP: fixed consistency 90.0%
- RP remains the weakest task, consistent with its more abstract role/style prompt format.

## Rule-Based vs Qwen2-Audio Disagreement
- A_rule_pass_qwen_pass: 19 (31.7%)
- B_rule_fail_qwen_pass: 39 (65.0%)
- C_rule_pass_qwen_fail: 0 (0.0%)
- D_rule_fail_qwen_fail: 2 (3.3%)
- unknown: 0 (0.0%)
- B cases indicate objective/rule thresholds are stricter than the audio LLM judge; C/D cases are higher priority for listening.

## Judge Consistency Checks
- Conflict rows detected: 14
- Fixed consistency uses the explicit score as the source of truth: score >= 4 means pass, score <= 3 means fail.

## Main Failure Modes
- speed_too_fast: 2
- energy_mismatch: 1
- emotion_mismatch: 1
- Current coarse labels suggest rate/energy/pitch thresholds need calibration, while RP failures often require human listening.

## Manual Review Recommendation
- Manual review list size: 10
- Review all C and D quadrant samples first, then B low-rule-score samples, then A positive controls.
- Fill `manual_consistent`, `manual_error_type`, and `manual_note` in manual_review_list.csv.

## Should We Expand to 300 Samples?
- Yes, but only after manually checking the review list and calibrating the rule-based thresholds. The 60-sample run proves the pipeline works, but Qwen2-Audio appears generous and objective energy thresholds are under-calibrated.
- Recommended next run: 100 per task / 300 total after fixing judge prompt strictness and objective threshold calibration.
