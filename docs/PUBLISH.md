# Release and publication gates

This repository is a research release. It is **not** a portable trainer.

## Before staging

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
```

Check that no private archive, model weights, checkpoint binary, raw log, corpus row, token array, server path, GPU UUID or credential is present. Historical Python is reference-only and must remain `.py.txt`.

## Git boundary

The local release may initialize Git, add files, commit, and set the `origin` URL. Do **not** push or create remote resources without the owner's explicit action.

```bash
git init -b main
git add .
git diff --cached --check
git diff --cached --stat
git status --short
git commit -m "Initial release: TianBao-HeteroTrain evidence and CPU tools"
git remote add origin https://github.com/zhuzhule2331/TianBao-HeteroTrain.git
```

The final push is owner-only. Do not add a fake co-author or rewrite history to imply an automated publication.
