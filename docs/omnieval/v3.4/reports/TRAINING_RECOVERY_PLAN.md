# Training Recovery Plan — After Step2516 Regression

- Date: 2026-12-11
- Scope: planning only. **No training, no continuation, no re-export** in V3.4.
- Basis: frozen V3.3 text regression, V3.4 multimodal retention, and historical
  training manifests. Facts and hypotheses are separated.

## 1. Verified facts

- Step2516 GSM8K: 65/100 vs Base 89/100 (−24 pp).
- Step2516 IFEval: 61/89 paired vs Base 73/89 (−13.5 pp).
- Step2516 C-Eval 0.76 vs 0.72; CMMLU 0.72 vs 0.78 (mixed).
- Step2516 persona/state: identity keyword 8/24 rows (12 unique duplicated),
  no-camera refusal 2/2 vs Base/QLoRA 0/2.
- Step2516 GSM failures are semantic reasoning errors, not answer extraction.
- IFEval has 17 truncation and 19 repetition flags (overlap), 27 unique anomalies.
- V3.4 multimodal results are reported separately; they are not assumed from
  “visual/audio modules are byte-identical.”

## 2. Hypotheses (not proven)

- The SFT mixture may be persona/format-heavy relative to math/instruction data.
- The final recovery stage may have continued too long without a capability gate.
- Loss alone is not a sufficient checkpoint selector.
- Similar persona samples may amplify identity behavior while reducing general
  reasoning if mixed without replay.

These are hypotheses. V3.3 did not run a controlled data-mixture ablation, so no
single learning rate or ratio should be declared the root cause.

## 3. Next training proposal

### Data composition

- Add **math replay** and **instruction-following replay** from independent
  training sources; do not train on the frozen GSM8K/IFEval test rows.
- Add a **general-capability retention** slice (broad text, code, multilingual,
  long context) at a measured token ratio.
- Keep persona/state data, but cap near-duplicate persona rows and record token
  share, not row share.
- Maintain a **held-out** split that is not the formal evaluation suites.

### Checkpoint gates

At every candidate checkpoint, run the fixed 324-core regression subset plus
the 12 unique persona/state questions:

- GSM8K ≥ Base − 2 pp.
- IFEval ≥ Base − 3 pp.
- C-Eval/CMMLU no more than 2 pp below Base.
- Persona/state not below the V3.3 Step2516 state result.
- Generation anomaly rate not above Base + 5 pp.
- No new empty/template/garbled/loop cases.

### Training controls

- Interleaved LoRA vs full-parameter SFT on the same data, same token budget.
- Early stopping and rollback to the last passing gate.
- Keep the frozen Base and V3.3 Step2516 as reference checkpoints.
- Report token-weighted data ratios and domain/length distributions.
- Do not use the formal test sets as replay data.

## 4. Deployment rule

Do not promote any checkpoint until the capability gate passes on the same
protocol. Base + System Prompt is the current fallback for persona/state; it
does not require a full-weight update and can be tested behind an Agent Harness.
