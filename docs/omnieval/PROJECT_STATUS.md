# Project Status — TianBao OmniEval V3.1

> **V3.2 addendum (2026-12-11):** the dual-GPU native-duplex deployment study is
> archived under `docs/omnieval/v3.2/`. It is a separate deployment-feasibility
> experiment; P1 single-GPU M1 has not passed. See `v3.2/OMNIEVAL_V3_2_STAGE_REPORT.md`.
>
> **V3.4 addendum (2026-12-11):** multimodal retention and final-stage summary
> are in `docs/omnieval/v3.4/`. Step2516 ChartQA 74/100 vs Base 63/100, but
> AISHELL CER mean 1.483 vs Base 0.216 with 9/30 special-token cases; Base+
> System Prompt identity is 2/12. Step2516 remains not deployable; V3.4 is
> PARTIAL (OCRBench/TextVQA/MVBench/full agent matrix NOT_TESTED).
>
> **V3.3 addendum (2026-12-11):** the Base vs historical QLoRA V4 vs Step2516
> paired text regression is archived under `docs/omnieval/v3.3/`. Step2516 is
> **not a deployment candidate**: GSM8K 0.65 vs Base 0.89 and IFEval 0.685 vs
> 0.820 on paired 89 rows, while C-Eval/CMMLU are mixed and persona/state
> improves. The result is PARTIAL; ChartQA/AISHELL/MVBench and the full agent
> matrix were not completed. No model was promoted.
>
> > **V3.2.1 addendum (2026-12-11):** a 13-case paired reliability guard is archived
> under `docs/omnieval/v3.2.1/`. B0 strict 0/13, B1 strict 12/13 transport (with
> 1200 ms gate latency); B1 is **client-assisted**, not model-native. D06
> background speech still false-triggers; D04/D05 semantic recovery is 4/6 by
> manual review. Real playback, actual speaker stop, and Stage2 per-request time
> remain UNAVAILABLE. M1 remains NOT_STARTED.

- Version: `TianBao-OmniEval-v3.1-P1-Base-20261208`
- Updated: 2026-12-08
- Model under test: MiniCPM-o 4.5 BASE, BF16
- Execution: one physical RTX 3090 (GPU1), standard vLLM, loopback test port only
- Training: **CLOSED**. No new training, continuation, retraining, or export.
- Production services 8025/8030: untouched.
- Dual-GPU / PP=2 / Omni stage deployment: **V3.2/V3.2.1 dual-GPU study separately authorized and archived; not M1 acceptance; PP=2 not tested.**

## Phase status

| Phase | Status | Evidence |
|---|---|---|
| P0 environment/model/data audit | **COMPLETE** | `reports/20261206_p0_v3/P0_GATE_REPORT.md` |
| P0 CPU metric/engineering tests | **COMPLETE, 38/38 OK** | `reports/20261206_p0_v3/METRICS_UNIT_TEST.log` |
| P1 standard vLLM BASE, single GPU | **COMPLETE_WITH_PARTIALS** | `P1_FORMAL_REPORT.md`, `reports/20261208_p1_formal/` |
| P1 native Omni / duplex | **BLOCKED_SINGLE_GPU / NOT_RUNTIME_TESTED** | P0 capability matrix; no `/v1/duplex` on standard vLLM |
| P1 Agent | **TEXT_SIDE_DIAGNOSTIC_ONLY** | no production tool parser/bridge; 760/762 responses, 0 scored |
| P2 historical LoRA review | **PENDING** | not started |
| P3 Step2516 evaluation | **NOT_STARTED** | export exists; model not loaded in this archive |
| M1 acceptance | **NOT_STARTED** | not evaluated |

## P1 suite status

| Suite | Status | Rows / result |
|---|---|---|
| P1.0 smoke | PASS | 5/5 |
| P1.1 token matrix | PASS | 56/56 legal cells; 1,680/1,680 measured requests |
| P1.2 text quality | COMPLETE_WITH_PARTIALS | CEval 73.2%, CMMLU 77.8%, GSM8K 88.0%, IFEval strict 80.4%; FollowBench unscored; LongBench_v2 0/100 at 4096 |
| P1.3 real context | COMPLETE_WITH_PARTIALS | 299/300 OK; 1 HTTP 400 boundary; 140/300 length-capped |
| P1.4 image + ChartQA | COMPLETE_WITH_PARTIALS | 3,000/3,000 + 2,500/2,500 OK; proxy metrics only |
| P1.5 video | COMPLETE_WITH_PARTIALS | 357 OK / 359 `SKIPPED_SIZE`; size-capped local coverage |
| P1.6 audio input | COMPLETE_WITH_PARTIALS | 1,100/1,100 OK; wildvoice unscored; thinking leakage |
| P1.7 audio output / duplex | BLOCKED | standard vLLM has no native duplex route |
| P1.8 agent | TEXT_SIDE_DIAGNOSTIC_ONLY | 760/762 OK, 2 BFCL read timeouts, 0 scored |
| P1.9 stability | PASS | 2,201/2,201, 3,600.9 s, TTFT P50 111.4 ms, drift +0.9% |

## Corrected interpretation rules

These rules are mandatory when quoting this archive:

1. **Single-token outputs have TPOT = N/A.** Do not quote 0.0 ms/token for one-token generations.
2. **An SSE chunk is not a token.** The recorder can measure first-visible-content TTFT and inter-chunk gaps; per-token ITL is only claimed where token events are known.
3. **19,408 tokens is the total KV-cache capacity**, not a single request's context length. The measured single request used at most 4,000 input + 16 output in the capacity probe; the formal matrix is bounded by 4096.
4. **4.74× is a theoretical KV-capacity estimate** at 4096 tokens/request, not a measured concurrency result. The formal quality/pilot runs used concurrency 1.
5. **BASE standard-vLLM single-GPU pass is not Omni pass.** Native audio output and full-duplex remain blocked/unverified.
6. **386 language tensors are byte-changed**; this does not mean every element in those tensors changed. 13 LLM norm tensors are byte-identical; 1,015 non-LLM tensors are identical; 0 NaN/Inf.
7. **Image/video scores are proxies on local subsets**, not official full-split benchmark results.
8. **760 agent HTTP successes are not 760 real task executions.** No tool parser/bridge or isolated state assertion was used.

## Archive boundaries

- Full local evidence package: raw requests, streaming events, logs, manifests, and GPU telemetry; **not for public redistribution**.
- Public slim package: source code, aggregated results, selected reports, charts, and reproduction notes only.
- No model weights, checkpoints, original datasets/media, private corpora, virtual environments, or credentials are included.
