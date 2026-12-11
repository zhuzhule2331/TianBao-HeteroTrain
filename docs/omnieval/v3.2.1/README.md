# EXP-DUPLEX-02 / OmniEval V3.2.1

Native full-duplex reliability increment for MiniCPM-o 4.5 BASE.

- Date: 2026-12-11 (Asia/Shanghai)
- Service: `ws://127.0.0.1:18030/v1/realtime?duplex=1`, PID 1429230
- Model: BASE, `/workspace/models/MiniCPM-o-4_5`
- GPU0: Thinker; GPU1: Talker + Code2Wav (+ display service)
- V3.2 archive: frozen; this run is independent
- M1 status: not tested / not accepted

## Paired arms

- **B0**: native auto-response policy; server VAD only for barge/modify.
- **B1**: system-layer VAD/force-listen gate; 1200 ms release silence; no commit for zero-speech input; bounded client `response.create` probe.

B1 is client-assisted and is not presented as model-native turn-taking improvement.

## Headline

| Arm | Strict transport | Functional | Notes |
|---|---:|---:|---|
| B0 | 0/13 | 13/13 | early D02N/D03; no D04/D05 recovery; D06 false |
| B1 | 12/13 | 11/13 | D06 background speech still false; 1.2 s gate latency |

## Files

- `reports/RELIABILITY_REPORT.md` — full paired analysis
- `reports/AUDIT_CORRECTIONS_V32.md` — corrections to frozen V3.2 counts/claims
- `reports/INTERRUPTION_REPORT_V321.md` — D04/D05 event chains
- `reports/STAGE_LATENCY_V321.md` — Stage0/Stage1, Stage2 unavailable, GPU peaks
- `reports/STAGE2_OBSERVABILITY.md` — why Stage2 is not measurable
- `reports/PLAYBACK_BUFFER_REPORT_V321.md` — no new playback device; V3.2 simulation frozen
- `reports/FULLDUPLEXBENCH_AUDIT.md` — 890 local samples, official scoring not run
- `reports/V321_METRIC_DEFINITIONS.md` — B0/B1 and strict definitions
- `data/V321_CASE_RESULTS_PUBLIC.jsonl` — sanitized, no transcripts
- `data/V321_SUMMARY.json` — machine-readable counts
- `data/V321_METRIC_SUMMARY.json` — GPU peaks and semantic labels
- `data/V321_INTERRUPTION_TABLE.csv` — cancellation/recovery timings
- `data/V321_SEMANTIC_REVIEW.json` — manual labels
- `data/V321_SEMANTIC_FAILURES.jsonl` — manual semantic failures
- `data/GPU_TELEMETRY_V321_PEAKS.csv` — per-case GPU peaks
- `reports/charts/` — reliability, early response, false trigger, interruption, roadmap
- `code/duplex_runner_v321.py`, `code/analyze_v321.py`, `code/charts_v321.py` — reproduction code

## Reproduction

```bash
cd /workspace/benchmark/omnieval_v3/results/20261211_140500_EXP-DUPLEX-02_BASE_gpu01_18030
/workspace/.venv-omni/bin/python duplex_runner_v321.py --policy b0 --raw-dir b0 --tag b0_formal --no-aggregate --gate-silence-ms 0 --response-timeout-s 25 --second-response-timeout-s 30
/workspace/.venv-omni/bin/python duplex_runner_v321.py --policy b1 --raw-dir b1 --tag b1_formal --no-aggregate --gate-silence-ms 1200 --response-timeout-s 25 --second-response-timeout-s 30
python3 analyze_v321.py
python3 charts_v321.py
```

## What is not claimed

- No real playback device; TTAP, real underrun, actual speaker stop are unavailable.
- Stage2 per-request decode time is unavailable.
- B1 semantic recovery is 2/3 for D04 and 2/3 for D05 by manual review, not 6/6.
- No FullDuplexBench official score.
- No M1 acceptance and no production test.
