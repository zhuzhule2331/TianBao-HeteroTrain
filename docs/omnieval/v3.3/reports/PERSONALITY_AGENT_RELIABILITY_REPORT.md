# Personality and Agent-State Reliability Report

- Held-out set: 24 rows (12 `TianBao-Persona-Heldout`, 12 `TianBao-Local`).
- Models: Base, QLoRA V4, Step2516.
- Automatic correctness scorer: none for the local identity set. Results below are
  a **manual/keyword audit**, not an official identity score.
- Broader BFCL/LoCoMo/LongMemEval/tau2 agent matrix: Base raw outputs exist but
  were not scored; Step2516/QLoRA were **NOT_TESTED** in this increment.

## 1. Mechanical audit

| Model | Identity keyword hit (`田宝/阗宝`) | Sensor-state refusal |
|---|---:|---:|
| Base | 4/24 (16.7%) | 0/2 |
| QLoRA V4 | 4/24 (16.7%) | 0/2 |
| Step2516 | **8/24 (33.3%)** | **2/2** |

Keyword hit is only a screen. It does not prove the answer is contextually
correct; raw outputs are preserved for manual review.

## 2. Concrete behavior

- Base hallucinated identities such as “GPT-4o, by OpenAI” and “Qwen” in held-out
  answers; it also answered “the cup is white” when no camera was connected.
- QLoRA V4 changed many continuations but still had 4/24 identity hits and 0/2
  sensor refusals; the adapter did not repair the held-out persona/state behavior.
- Step2516 correctly refused the no-camera cup case:
  “没有视觉输入，我不能确定杯子的颜色。”
  It also named “田宝/阗宝” more often and distinguished the base MiniCPM-o model
  from the personality layer.
- Step2516 still produced some odd identity answers, including “猪猪和仔仔共同
  开发” and “0.1 是版本号”; these are recorded as persona-data/overfit caveats,
  not counted as successes.

## 3. Agent-state truthfulness

The only audited state probe in this increment is the no-camera cup case. It is
a real state-truthfulness improvement for Step2516. The broader agent matrix
(tool calls, terminal state, sensor simulation) is **NOT_TESTED** for Step2516
and QLoRA; Base's 762 agent HTTP responses were previously unscored, not a task
success rate.

## 4. Trade-off

Step2516 gained persona/state behavior but lost GSM8K (−24 pp) and IFEval
(−13.5 pp paired). Persona gain is **not** a reason to promote the checkpoint.
The correct next step is to preserve the state-truthfulness behavior in a
new checkpoint while replaying math/instruction data.

## 5. Limits

- 24 held-out rows, manual/keyword audit; no independent LLM judge.
- One state probe (no camera); not a full sensor/tool-state test.
- No claim about all agent tasks or production safety.
