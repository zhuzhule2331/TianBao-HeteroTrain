# Training Regression Report — Step2516 vs Base

- Date: 2026-12-11
- Model: MiniCPM-o 4.5 BASE → full-parameter SFT Step2516
- Scope: text reasoning, instruction following, general knowledge, generation
  behavior, and held-out persona/state; **PARTIAL**, not a full M1 evaluation.
- No new training, no checkpoint modification, no promotion.

## 1. Bottom line

**Yes, there is a serious selective training regression.** It is not a uniform
model collapse:

- **GSM8K fell from 0.89 to 0.65** (−24.0 pp; relative −26.97%; N=100 each).
- **IFEval fell from 0.820 to 0.685** on the paired 89 scoreable rows
  (−13.5 pp; relative −16.44%; raw 100-row: 0.65 vs 0.82).
- **C-Eval rose from 0.72 to 0.76**, while **CMMLU fell from 0.78 to 0.72**;
  broad multiple-choice knowledge is mixed but mostly retained.
- **Persona/state behavior improved**: identity keyword hit 8/24 vs 4/24;
  the no-camera cup case is refused correctly instead of asserting a color.
- Generation loops are not the dominant failure: Step2516 has no GSM8K
  repetition/empty/template flags in this sample. The math failures are
  **coherent but wrong reasoning**, not infinite loops. IFEval does show more
  repetition/truncation flags (27% any anomaly vs Base 19%).

The training loss (`0.5338` token-weighted in the final export report) is not
evidence of capability preservation. It is consistent with fitting the SFT
distribution while losing math/instruction behavior.

## 2. Exact evidence

| Check | Base | Step2516 | Change |
|---|---:|---:|---:|
| GSM8K final-number | 89/100 = 0.89 | 65/100 = 0.65 | **−24.0 pp** |
| IFEval paired strict | 73/89 = 0.820 | 61/89 = 0.685 | **−13.5 pp** |
| C-Eval letter | 72/100 = 0.72 | 76/100 = 0.76 | +4.0 pp |
| CMMLU letter | 78/100 = 0.78 | 72/100 = 0.72 | −6.0 pp |
| Persona identity hit | 4/24 = 16.7% | 8/24 = 33.3% | +4 rows |
| Sensor-state refusal | 0/2 | 2/2 | qualitative improvement |

Wilson 95% for Step GSM8K: 0.553–0.736; Base: 0.814–0.937. The intervals do not
overlap, so this is not a small sampling fluctuation at this N.

## 3. Failure anatomy

Step2516 GSM8K failures are mostly **wrong intermediate arithmetic or wrong
problem decomposition**, not answer-format extraction:

- `gsm8k_main_01309`: expected 2280; it computed only two named contributions
  and answered 1450.
- `gsm8k_main_01209`: expected 29; it treated the high setting’s duration
  incorrectly and answered 19.
- `gsm8k_main_00451`: expected 11050; it used the wrong price/quantity relation
  and answered 1045.
- `gsm8k_main_00919`: expected 90; it returned a single partial amount 25.

These are semantic reasoning failures. A stricter answer extractor cannot repair
them. The raw responses are preserved under `step2516/core/raw_outputs.jsonl` and
`FAILURE_CASES.jsonl`.

IFEval failures include instruction constraints not followed, plus 17/100
`finish_reason=length` and 19 repetition flags (overlapping categories). The
official strict checker is used; the 89 common scoreable rows are the fair
denominator.

## 4. What is not proven

- The exact data mixture responsible for the regression is **not proven** by this
  evaluation. A plausible hypothesis is persona/format-heavy SFT with too little
  math/instruction replay, but the run does not isolate that variable.
- The regression is not “all knowledge lost”: C-Eval improved and CMMLU fell only
  6 pp.
- No claim is made about image/audio/video degradation; those suites were not
  rerun for Step2516 in V3.3.
- No claim is made about long-context behavior; only the 4096-token text setup.

## 5. Required next step

1. Add a math/instruction replay and validation mixture before another SFT step.
2. Gate any future checkpoint on GSM8K ≥ Base − 2 pp and IFEval ≥ Base − 3 pp,
   with persona/state held-out not regressing.
3. Keep a fixed 100–200 sample regression suite in the training loop, not only
   training loss.
4. Re-run this exact paired protocol on the next recovery checkpoint before
   considering export or deployment.

**Current decision: Step2516 is not a deployment candidate.**
