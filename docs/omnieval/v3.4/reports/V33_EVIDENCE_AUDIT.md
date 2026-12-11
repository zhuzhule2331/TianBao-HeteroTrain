# V3.3 Evidence Audit

- Audit date: 2026-12-11
- Scope: frozen V3.3 results, manifests, report claims, and public release
- This is a **correction/qualification** file. It does not rewrite the published V3.3 commit.

## 1. 524 records vs 324 shared core

The three model result sets contain **524 rows each**:

- 324 core rows: 100 GSM8K + 100 IFEval + 100 FollowBench + 24 persona rows.
- 200 general rows: 100 C-Eval + 100 CMMLU.

The **324-row core** is a shared comparison subset, not 324 independent
held-out items. The 200 general rows are also benchmark test items. “524 model
executions” must never be written as “524 independent held-out samples.”

The persona part is worse than a simple count: the 24 rows are **12 unique
questions duplicated** under two dataset labels (`TianBao-Persona-Heldout` and
`TianBao-Local`). Evidence: `manifests/p1_holdout.jsonl` has identical
`messages[0].content` pairs and the same `source_path`
`persona_identity_v3_heldout.jsonl`. The valid independent held-out count is
**12 unique questions**, with 24 repeated executions/rows. V3.3's “24 held-out”
label is therefore inflated; the audit reports 12 unique.

## 2. Why IFEval has 89 scored Base rows

The 100 Base IFEval records all have `status=OK`. Eleven have
`score.scored=false` with:

`LookupError: Resource 'punkt_tab' not found` from the NLTK sentence splitter.

This is a **scorer dependency failure**, not a missing benchmark item and not an
empty model answer. The current V3.3 Step/QLoRA run had all 100 rows scoreable;
the fair Base-comparable denominator is the 89 Base-scoreable IDs. The report
uses that paired denominator and must not call it “only 89 benchmark questions
exist.”

## 3. FollowBench

All 100 FollowBench rows were executed for all three models, but no frozen
official checker is present. The rows are **UNSCORED**; the main capability
table must not present them as a quality score. Only raw outputs and generation
anomaly flags are meaningful in V3.3.

## 4. Persona held-out

- Unique questions: **12**, not 24.
- Source: `persona_identity_v3_heldout.jsonl`; both dataset labels reuse the
  same 12 questions.
- `training_overlap=false` is recorded in the manifest, but duplication means the
  effective sample size is 12. Any confidence interval computed over 24 treats
  duplicated rows as independent and is too narrow.
- Keyword hit rate is not full persona accuracy; it is only a screen.

## 5. QLoRA adapter identity

The vLLM server was started with Base weights and:

`--enable-lora --lora-modules qlora=<best_adapter>`

The server log says `Loaded new LoRA adapter: name 'qlora'`; requests used
`model=qlora`; Base requests used `model=qlora-base`. On the final 324 core
shared rows, **182/324** QLoRA outputs differ from Base, so the adapter was not
silently ignored. This is interface evidence, not proof that every LoRA layer
was applied; the loader warned that some unrelated modules were not Punica
mapped.

## 6. GSM8K error type

Inspection of Step2516 wrong answers shows **semantic reasoning/decomposition
errors**, not answer extraction:

- expected 2280, model produced a coherent but incomplete sum 1450;
- expected 29, model used the wrong duration and produced 19;
- expected 11050, model used a wrong price/quantity relation and produced 1045.

The raw answers are in `step2516/core/raw_outputs.jsonl` and
`FAILURE_CASES.jsonl`.

## 7. Step2516 performance and output length

`run_v33_perf.py` calls `stream_chat` without `ignore_eos` and does **not** record
an `ignore_eos` or `max_tokens` field in `PERFORMANCE_RESULTS.jsonl`. Therefore:

- `ignore_eos` was **not set** (equivalent to false by omission);
- actual completion lengths were 15, 32, or 37 tokens because the model emitted
  EOS early;
- the target `out=128` was a cap, not a forced length;
- the TTFT/TPOT table cannot be interpreted as a fixed-output-length benchmark.

A corrected performance run must set `ignore_eos=true` only for performance,
record `max_tokens`, and keep quality/repetition runs on normal EOS.

## 8. IFEval repetition vs truncation

V3.3 counts were 19 REPETITION and 17 MAX_TOKENS, overlapping. They are distinct:

- `MAX_TOKENS` means the 512-token cap was hit; it is not automatically a loop;
- `REPETITION` is a 6-gram/line repetition threshold, not a proof of an infinite
  loop;
- an answer can be both truncated and repetitive;
- a long but non-repeating answer is neither.

The report must not say “17 loops.” It should say “17 truncation flags, 19
repetition flags, 27 unique any-anomaly cases.”

## 9. Public manifest exposure

The V3.3 public repository included:

- `docs/omnieval/v3.3/data/V33_CORE_MANIFEST.jsonl`
- `V33_GENERAL_MANIFEST.jsonl`
- `V33_HOLDOUT_MANIFEST.jsonl`

These contain full third-party benchmark prompts/answers (GSM8K, IFEval,
C-Eval, CMMLU, FollowBench) and private persona prompts. The V3.3 slim zip also
included them. This is a **public-release data-exposure issue**, not a model
result error.

Action for V3.4:

- do not include full benchmark/private manifests in the public slim package;
- publish only sample IDs, counts, hashes, and provenance pointers;
- keep full manifests in the local full research archive only;
- record this as a V3.3 revision item, without rewriting the user's published
  commit.

## 10. Corrected wording

Use:

- “524 model executions (324 shared core + 200 general), 12 unique persona
  held-out questions duplicated into 24 rows.”
- “IFEval 89 Base-scoreable rows; 11 Base rows had an NLTK scorer dependency
  error.”
- “FollowBench executed but unscored.”
- “17 truncation flags, 19 repetition flags, 27 unique IFEval anomaly cases.”
- “Step2516 performance did not force output length; ignore_eos was not set.”
