# Examples

- `interleaved_events.log` — a small synthetic teaching fixture showing two ranks' concatenated JSON events. It is not a real rank log.
- `../historical/example_manifest.json` — a structurally valid TT_RAW_V1 manifest fixture using the public Step2516 metadata. The referenced multi-GiB binaries are not included.

Run:

```bash
PYTHONPATH=src python -m tianbao_heterotrain events examples/interleaved_events.log
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
```
