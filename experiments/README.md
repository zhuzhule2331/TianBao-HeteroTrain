# Experiment index

The public repository does not contain raw experiment logs or private plans. It contains:

- `benchmarks/claims.json` — frozen claim ledger with evidence references and hashes;
- `benchmarks/verified_metrics.json` — aggregate values used by the CLI and Explorer;
- `benchmarks/results.md` — numeric results with scope;
- `docs/experiment_history.md` — journey and status;
- `docs/failure_analysis.md` — failures and incomplete work.

Private evidence remains under the release handoff's `00_PRIVATE_ARCHIVE/` and is not part of Git. Raw logs, token arrays, corpus rows, weights and checkpoint binaries are intentionally excluded.

Use the read-only commands:

```bash
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain metrics
PYTHONPATH=src python -m tianbao_heterotrain budget
```
