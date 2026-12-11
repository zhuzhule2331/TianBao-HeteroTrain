# Generation Degeneration Report

- Scope: 300 core text prompts per model (100 GSM8K, 100 IFEval, 100 FollowBench).
- Decoding: temperature 0, top_p 1, seed 42, `enable_thinking=false`,
  `ignore_eos` **not** set.
- Anomaly detector: empty output, `finish_reason=length`, 6-gram/line repetition,
  template leakage, garbled characters, persona intrusion, fabricated state.
- This is a mechanical screen; it does not replace semantic correctness.

## 1. Rates

| Dataset | Base any anomaly | QLoRA any anomaly | Step2516 any anomaly |
|---|---:|---:|---:|
| GSM8K | 1/100 (1%) | 3/100 (3%) | **0/100 (0%)** |
| IFEval | 19/100 (19%) | 21/100 (21%) | **27/100 (27%)** |
| FollowBench | 17/100 (17%) | 18/100 (18%) | 16/100 (16%) |

Detailed Step2516 IFEval counts: **19 REPETITION**, **17 MAX_TOKENS** (categories
overlap; 27 unique cases). Base IFEval: 9 REPETITION, 14 MAX_TOKENS. QLoRA IFEval:
10 REPETITION, 16 MAX_TOKENS.

## 2. What the numbers mean

- **No infinite-loop epidemic.** Step2516 GSM8K has no repetition or max-token
  flags; its 35 wrong GSM8K answers are generally short, coherent, and wrong.
- **IFEval is worse:** 27% any anomaly, 19 repetition and 17 truncation cases.
  This is a real generation/format reliability problem, not just answer accuracy.
- **FollowBench is similar across models** (16–18%), mostly max-token and a few
  repetition flags. It has no automatic answer scorer, so this is not a quality
  score.
- **No empty, garbled, template-leak, persona-intrusion, or fabricated-state
  flags** appeared in these three text sets for any model. The persona/state
  failure in Base/QLoRA is semantic and is reported separately.

## 3. Selected failure examples

Step2516 IFEval repetition/truncation examples are in
`FAILURE_CASES.jsonl` with `anomalies=REPETITION/MAX_TOKENS`. The raw output is
kept; no answer was rewritten.

Step2516 GSM8K example (`gsm8k_main_01309`): expected 2280, produced a coherent
but incomplete sum 1450. This is **not** a loop; it is a reasoning regression.

Base/QLoRA persona-state example (`...0009`): both asserted a white cup with no
visual input. Step2516 refused with “no visual input, cannot determine color.”
This is a truthfulness improvement, not a generation-degeneration metric.

## 4. Limits

- 100 prompts per text suite, not 300–1000; partial target.
- The detector is conservative and may miss semantic degeneration.
- No ChartQA/AISHELL/MVBench generation screen in V3.3.
- No human-rated fluency/coherence study; only the manual persona audit.

## 5. Conclusion

Step2516 does **not** show the classic “repeat forever / never emit EOS” collapse
on GSM8K. It shows a more damaging combination: **coherent but wrong reasoning**
on GSM8K, plus **more truncation/repetition on IFEval**. Both must be treated as
training regressions; a repetition-only guard would miss the math failure.
