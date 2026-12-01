# Results

All values below are aggregate claims. Raw private evidence is not distributed.

## Training

| Claim | Value | Grade | Scope |
|---|---:|---|---|
| Language parameters | 8,189,195,264 | A | language backbone only |
| Final step | 2,516 | A | experimental SFT |
| Max real sequence | 7,939 tokens | A | committed report |
| Final 624-step input tokens | 1,603,754 | A | 1892→2516 |
| Final 624-step target tokens | 17,309 | A | token-weighted |
| Final 624-step loss | 0.533848198 | A | not an independent quality score |

## Historical ABBA

| Baseline | Candidate | Ratio | Inputs / targets | Grade |
|---:|---:|---:|---:|---|
| 141.653759 input tok/s | 265.394299 input tok/s | 1.873542× | 16,371 / 17 | H |

Fixed-sample 8K historical record; not re-run from the final archive.

## Capacity

| Experiment | Result | Grade | Boundary |
|---|---:|---|---|
| 32K synthetic one-step | 194.569906 s; 336.824955 input tok/s; 14.410/20.725 GiB | A | P10 BF16 + activation offload; optimizer reset |
| 40K split-layer inference | 40,952 prompt + 8 decode; 5.625 GiB KV; prefill 44.537730 s; decode 1.897197 s | A | synthetic; not training/TP/CP |

## Optimizer

| Experiment | Result | Grade | Boundary |
|---|---:|---|---|
| CPU thread screen, 12 vs 2 | 40.658473 vs 41.334711 s | A | short screen; not production optimum |
| Native overlap, 2 threads | 10.445390→8.471331 s (−18.90%) | A | native update only |
| Full step overlap | 41.334711→40.738258 s (−1.44%) | A | not 18.9% end-to-end |

## Evaluation

| Experiment | Result | Grade |
|---|---:|---|
| Short DP1 | 216.853948 s | A |
| Short DP2 | 113.247167 s | A |
| Short speedup | 1.914873× | A |
| Identical answers | 189/189 | A |
| Reference NLL sum delta | 0.0 | A |

## Quality

| Metric | 2516 |
|---|---:|
| Strict objective | 86/115 |
| Math | 1/30 |
| Long exact | 3/8 |
| Production promoted | false |

Not a production quality certification; no complete BASE/QLoRA human comparison.
