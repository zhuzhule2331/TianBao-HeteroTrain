# Public Release Security Audit — V3.1 to V3.4

- Date: 2026-12-11
- Scope: tracked files on `docs/omnieval-v3.4-multimodal` at `aff961c`;
  public release zips V3.1, V3.2, V3.2.1, V3.3, V3.4; public archive directories;
  the four published remote branches.
- Method: read-only Git inspection, ZIP listing and schema inspection, tracked-file
  grep, field-length measurement, secret-pattern scan. No sensitive payload is
  reproduced in this report.
- Verdict: **RELEASE_BLOCKED for merging the V3.3/V3.4 branches into `main` as-is.**

## 1. Confirmed issues

### SEC-01 — V3.3 public package contains full benchmark questions and private persona prompts

**Severity: HIGH — release blocker.**

Affected paths:

- `docs/omnieval/releases/TianBao-OmniEval-v3.3-Regression-20261211.zip`
- `docs/omnieval/v3.3/data/V33_CORE_MANIFEST.jsonl`
- `docs/omnieval/v3.3/data/V33_GENERAL_MANIFEST.jsonl`
- `docs/omnieval/v3.3/data/V33_HOLDOUT_MANIFEST.jsonl`

The ZIP contains 324 core rows, 200 general rows, and 24 holdout rows. The
records include `messages` and `expected_answer` fields. Core `messages` reach
about 11k characters; the holdout records contain the project persona/state
prompts and their expected answers. The general manifest contains full
third-party evaluation questions. These are not aggregate statistics.

The same files are tracked in commit `d35fbe0` on
`docs/omnieval-v3.3-regression`, and are inherited by `aff961c` on
`docs/omnieval-v3.4-multimodal`. They are present in the published remote
branches. Any clone of those branches receives the payload.

Impact: full third-party benchmark items/answers and project-private persona
prompts are publicly redistributed. Redistribution may also breach dataset
licenses (SEC-04). This is not a credential leak, but it is a public-data
exposure.

### SEC-02 — V3.4 branch ancestry inherits the V3.3 exposure

**Severity: HIGH — release blocker.**

`docs/omnieval-v3.4-multimodal` is a direct descendant of
`docs/omnieval-v3.3-regression`. Even though the V3.4 public ZIP excludes full
manifests, merging the V3.4 branch into `main` would also publish the V3.3
manifest files from history/tree. A clean V3.4 ZIP alone does not make the
branch safe to merge.

### SEC-03 — Personal identity in Git commit metadata

**Severity: MEDIUM — user decision required.**

Commit `ba291e2` (the merge on `main`) has an author identity containing a
personal name and a personal email address. This is Git metadata, not a file in
the tree. It is already present on `origin/main` and every descendant branch.
Removing it requires history rewriting, which is outside this task and is
forbidden for the assistant. The exact value is intentionally omitted here.
The user must decide whether to keep it, replace future author identities, or
rewrite history personally.

### SEC-04 — Third-party dataset licenses not fully verified

**Severity: MEDIUM — legal review required.**

The V3.3 manifests cover GSM8K, IFEval, FollowBench, C-Eval, CMMLU, ChartQA,
AISHELL, MVBench, and related evaluation data. Their licenses differ; some may
allow redistribution, others may not. This audit does **not** declare a license
violation. It records that redistribution rights were not verified before the
V3.3 ZIP was published. Do not republish the full manifests until each dataset's
license and attribution requirements are checked.

## 2. Reviewed and assessed as low risk

| Area | Finding |
|---|---|
| V3.1 public ZIP | `FROZEN_MANIFEST_V3.json` is metadata only: dataset names, paths, checksums, row counts, task-type counts. No question/answer/prompt fields; longest string about 227 chars. Low risk after path/license review. |
| V3.2 public ZIP | 90 synthetic duplex cases; manifest has scenario/expected labels, not private text. Results file has metrics and failure reasons, not raw model transcripts. Low risk. |
| V3.2.1 public ZIP | 13 synthetic/derived cases; short `prompt_text` values are test utterances, including public AISHELL-derived text. No private chat. Low risk. |
| V3.4 public ZIP | 31 files; no manifest or `.jsonl` entries. Reports, aggregates, code, charts, and the project-level system prompt only. No test questions, answers, raw outputs, or weights. Low risk as a standalone package. |
| V3.4 reports/code | No full benchmark rows or private chat; `run_system_prompt.py` contains the approved project persona prompt, not private training corpus. Low risk. |
| V3.3 `PAIRED_MODEL_RESULTS.csv` | 1,572 rows of scores, finish reasons, token counts, anomaly metrics; no raw completion text. Low risk. |
| Historical V3.1/V3.2 archives | Aggregate reports and charts; no credentials found. License review still applies to third-party names/statistics. |

## 3. Secret and personal-data scan

- 315 tracked files scanned. **No** API keys, HF tokens, GitHub tokens, private
  keys, passwords, `.env`, `.netrc`, or credential files found.
- No personal email address or phone number found in tracked file contents.
- Local absolute paths are not present in the tracked public docs. Release ZIPs
  use `/workspace` placeholders.
- The only personal identifier found is the Git commit author metadata in
  SEC-03; it is not in the working tree.
- The V3.4 **full local archive** contains raw outputs and full manifests. It is
  for local research only and must not be uploaded or attached to a release.

## 4. Release decision

- **Do not merge** `docs/omnieval-v3.3-regression` or
  `docs/omnieval-v3.4-multimodal` into `main` while SEC-01/SEC-02 are unresolved.
- The V3.4 public slim ZIP may be distributed as a standalone artifact, with the
  explicit caveat that it is not a merge of the branch history.
- V3.3 public ZIP should be treated as **quarantined**: do not cite it as a
  sanitized public dataset package.
- No Git history rewrite, remote-branch deletion, visibility change, or archive
  replacement was performed by the assistant.

## 5. Remediation plan

1. **Quarantine** the V3.3 ZIP and any copy of the three manifest files. Do not
   attach them to issues, releases, or chat.
2. **Publish aggregates only.** Keep `MODEL_COMPARISON_SUMMARY.json`,
   `PAIRED_MODEL_RESULTS.csv` (scores only), reports, and charts. Exclude every
   record with `messages`, `expected_answer`, or raw output fields.
3. **Build a sanitized V3.3 replacement** in a new versioned archive (for
   example `v3.3.1-public`), with the manifests removed and a new SHA256. Do not
   overwrite the already-published V3.3 ZIP; label the old one quarantined.
4. **Keep V3.4 separate.** Publish the V3.4 slim ZIP from its own commit, not by
   merging the V3.4 branch into `main`.
5. **License review.** Record the license and attribution for each third-party
   dataset before any full-question redistribution. If a license forbids
   redistribution, publish only counts and aggregate scores.
6. **Commit identity.** The user decides whether to keep, replace, or rewrite the
   personal author metadata. The assistant will not rewrite history.
7. **Add a release gate.** A CPU-only packaging check should reject JSON/JSONL
   containing `messages`, `expected_answer`, `prompt_text` longer than a fixed
   threshold, secret patterns, email addresses, or private-key markers.

## 6. Safe-to-publish list

- V3.1 metadata, aggregate CSV/JSON, reports, charts, code, and RUNBOOK.
- V3.2/V3.2.1 synthetic case manifests, aggregate metrics, reports, charts,
  code, and configs with `/workspace` placeholders.
- V3.3 aggregate tables, scores CSV, reports, charts, and code.
- V3.4 public slim ZIP, reports, aggregates, charts, code, and the project-level
  system prompt.
- All SHA256 manifests and reproduction notes, provided they do not embed the
  excluded payloads.

## 7. Must-remove / must-not-publish list

- `V33_CORE_MANIFEST.jsonl`
- `V33_GENERAL_MANIFEST.jsonl`
- `V33_HOLDOUT_MANIFEST.jsonl`
- The current V3.3 public ZIP (until replaced)
- Any full V3.4 archive, raw output JSONL, full media manifest, or weights
- Any future merge commit that brings the above files into `main`

## 8. Verification evidence

- V3.4 public ZIP: `unzip -l` shows 31 files; no `MANIFEST` or `.jsonl` entries.
- V3.3 ZIP: three `.jsonl` manifest entries, 548 rows total, including
  `messages` and `expected_answer`.
- Secret scan: zero matches across tracked files and all five release ZIPs.
- Personal-data scan of file contents: zero email/phone matches.
- Git ancestry: V3.4 contains V3.3; V3.3 contains V3.2.1; all contain `main`.
- No Git write operation was executed during this audit.

**Final status: RELEASE_BLOCKED.**
