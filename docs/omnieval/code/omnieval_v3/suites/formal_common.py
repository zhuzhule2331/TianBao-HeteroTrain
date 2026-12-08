"""Shared formal-P1 helpers: resume IO, think stripping, scoring, summaries.

All scores in this module are either:
  - official-protocol implementations that are small enough to freeze locally
    (CEval/CMMLU letter accuracy, GSM8K final number, ChartQA relaxed accuracy,
    VQA normalized match, DocVQA/InfographicVQA ANLS, CER/WER), or
  - explicitly labelled frozen proxies where the official scorer is not present.
Nothing here is allowed to turn an unscored row into a score.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S | re.I)
THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.I)


def strip_think(text: str) -> tuple[str, bool]:
    """Remove a complete or trailing-unclosed think block; report whether seen."""
    if not text:
        return "", False
    had = bool(THINK_OPEN_RE.search(text))
    cleaned = THINK_RE.sub("", text)
    if THINK_OPEN_RE.search(cleaned):
        cleaned = THINK_OPEN_RE.split(cleaned, maxsplit=1)[0]
    return cleaned.strip(), had


def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = text.replace(" ", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n。.，,;；:：!?！？'\"“”‘’()（）[]【】{}<>")
    return text


def normalize_loose(text: str) -> str:
    text = normalize_answer(text)
    return re.sub(r"[\s\-_/]+", "", text)


def tokenize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    # Keep Latin words/numbers and individual CJK characters.
    tokens = re.findall(r"[a-z0-9]+|[一-鿿]", text)
    return tokens


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def strip_asr_wrapper(text: str) -> str:
    """Remove MiniCPM's optional ASR wrapper and its inline WER JSON."""
    cleaned = re.sub(r"^\s*The text of the given speech is\s*:\s*", "", text or "", flags=re.I)
    cleaned = re.sub(r"\s*\|\|\|\s*\{.*?\}\s*$", "", cleaned, flags=re.S)
    return cleaned.strip()


def _asr_chars(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return [ch for ch in normalized if ch.isalnum()]


def cer(reference: str, hypothesis: str) -> float:
    ref = _asr_chars(reference)
    hyp = _asr_chars(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKC", reference or "").lower())
    hyp = re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKC", hypothesis or "").lower())
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def token_f1(prediction: str, reference: str) -> float:
    pred = tokenize_words(prediction)
    ref = tokenize_words(reference)
    if not pred or not ref:
        return 0.0
    overlap = Counter(pred) & Counter(ref)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    pred = tokenize_words(prediction)
    ref = tokenize_words(reference)
    if not pred or not ref:
        return 0.0
    lcs = lcs_length(pred, ref)
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def anls(prediction: str, reference: str, threshold: float = 0.5) -> float:
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return 0.0
    distance = edit_distance(list(pred), list(ref))
    similarity = 1.0 - distance / max(len(pred), len(ref))
    return similarity if similarity >= threshold else 0.0


_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_number(text: str) -> str | None:
    if not text:
        return None
    if "####" in text:
        text = text.split("####")[-1]
    numbers = _NUMBER_RE.findall(text.replace(",", ""))
    return numbers[-1] if numbers else None


def numbers_close(a: str, b: str, rel_tol: float = 0.05) -> bool:
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return False
    if fb == 0:
        return abs(fa) <= 1e-12
    return abs(fa - fb) / abs(fb) <= rel_tol


def relaxed_accuracy(prediction: str, reference: str) -> float:
    """ChartQA-style relaxed accuracy: 5% numeric tolerance, else normalized exact."""
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return 0.0
    pred_num = extract_number(pred)
    ref_num = extract_number(ref)
    if pred_num is not None and ref_num is not None and numbers_close(pred_num, ref_num):
        return 1.0
    return 1.0 if normalize_loose(pred) == normalize_loose(ref) else 0.0


def vqa_accuracy(prediction: str, reference: str) -> float:
    """Normalized-match VQA proxy (the manifest carries one reference, not 10)."""
    pred = normalize_loose(prediction)
    ref = normalize_loose(reference)
    if not pred or not ref:
        return 0.0
    if pred == ref:
        return 1.0
    # A short answer embedded in a sentence is still a hit for this proxy.
    pred_spaced = normalize_answer(prediction)
    ref_spaced = normalize_answer(reference)
    if len(ref_spaced) <= 40 and re.search(r"(?<!\w)" + re.escape(ref_spaced) + r"(?!\w)", pred_spaced):
        return 1.0
    if len(ref) <= 40 and ref in pred:
        return 1.0
    return 0.0


def contains_match(prediction: str, reference: str) -> float:
    pred = normalize_loose(prediction)
    ref = normalize_loose(reference)
    if not pred or not ref:
        return 0.0
    return 1.0 if ref in pred else 0.0


ANSWER_MARKER_RE = re.compile(r"(?:正确答案|答案|Answer|answer)\s*[:：]\s*")


def extract_final_answer(text: str) -> str:
    """Extract the final answer from a verbose model response.

    This is a frozen post-processing rule for VQA-style rows: use the text after
    the last Answer:/答案: marker, else the last non-empty line.  The raw
    response is preserved; the strict full-response score is also reported.
    """
    text = (text or "").strip()
    if not text:
        return ""
    matches = list(ANSWER_MARKER_RE.finditer(text))
    if matches:
        candidate = text[matches[-1].end() :].strip()
        if candidate:
            first_line = candidate.splitlines()[0].strip()
            return first_line.strip(" *`\"'“”‘’")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return lines[-1].strip(" *`\"'“”‘’")
    return text.strip(" *`\"'“”‘’")


def extract_choice_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    marked = re.search(r"(?:正确答案|答案|Answer|answer)\s*[:：]?\s*\(?([A-D])\b", stripped)
    if marked:
        return marked.group(1).upper()
    compact = stripped.strip(" \t\r\n。.，,;；:：()（）[]【】")
    if re.fullmatch(r"\(?([A-D])\)?", compact, re.I):
        return compact.strip("() ")[0].upper()
    first_line = stripped.splitlines()[0].strip()
    # Only a standalone option token, e.g. "B." / "(B)" / "B:" — not "Banana".
    match = re.match(r"^\(?([A-D])\)?\s*[.。、),:：]\s*", first_line)
    if match:
        return match.group(1).upper()
    return None


def option_index_from_text(text: str, options: list[str]) -> int | None:
    letter = extract_choice_letter(text)
    if letter and "A" <= letter <= "D":
        index = ord(letter) - ord("A")
        if index < len(options):
            return index
    normalized = normalize_loose(text)
    for index, option in enumerate(options):
        opt = normalize_loose(option)
        if opt and (normalized == opt or opt in normalized):
            return index
    return None


LONG_BENCH_F1 = {
    "narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa",
    "2wikimqa", "musique", "dureader", "triviaqa",
}
LONG_BENCH_ROUGE = {"gov_report", "qmsum", "multi_news", "vcsum", "samsum"}
LONG_BENCH_ACC = {
    "trec", "lsht", "passage_count", "passage_retrieval_en", "passage_retrieval_zh",
}
LONG_BENCH_EDIT = {"lcc", "repobench-p"}


def score_longbench(task_type: str, prediction: str, reference: str) -> dict[str, Any]:
    task = (task_type or "").lower()
    if task in LONG_BENCH_F1:
        value = token_f1(prediction, reference)
        metric = "token_f1_proxy"
    elif task in LONG_BENCH_ROUGE:
        value = rouge_l(prediction, reference)
        metric = "rouge_l_proxy"
    elif task in LONG_BENCH_ACC:
        value = 1.0 if normalize_loose(prediction) == normalize_loose(reference) else 0.0
        metric = "normalized_exact_proxy"
    elif task in LONG_BENCH_EDIT:
        value = anls(prediction, reference, threshold=0.0)
        metric = "edit_similarity_proxy"
    else:
        value = 0.0 if normalize_loose(prediction) != normalize_loose(reference) else 1.0
        metric = "normalized_exact_proxy"
    return {"scored": True, "metric": metric, "score": value, "correct": value >= 0.999}


def score_text_row(row: dict[str, Any], output: str) -> dict[str, Any]:
    dataset = str(row.get("dataset"))
    reference = row.get("expected_answer")
    if dataset in {"CEval", "CMMLU", "LongBench_v2"}:
        expected = extract_choice_letter(str(reference)) if reference is not None else None
        got = extract_choice_letter(output)
        return {
            "scored": expected is not None,
            "metric": "mc_letter_official_equivalent",
            "expected": expected,
            "got": got,
            "score": 1.0 if expected is not None and got == expected else 0.0,
            "correct": expected is not None and got == expected,
        }
    if dataset == "GSM8K":
        expected = extract_number(str(reference)) if reference is not None else None
        got = extract_number(output)
        return {
            "scored": expected is not None,
            "metric": "gsm8k_final_number",
            "expected": expected,
            "got": got,
            "score": 1.0 if expected is not None and got == expected else 0.0,
            "correct": expected is not None and got == expected,
        }
    if dataset == "LongBench":
        if reference is None:
            return {"scored": False, "metric": "no_reference", "score": None, "correct": None}
        return score_longbench(str(row.get("task_type") or ""), output, str(reference))
    return {
        "scored": False,
        "metric": f"unscored_{dataset}",
        "score": None,
        "correct": None,
        "reason": "no frozen official scorer in this environment",
    }


def score_media_row(row: dict[str, Any], output: str) -> dict[str, Any]:
    dataset = str(row.get("dataset"))
    reference = row.get("expected_answer")
    if reference is None or reference == "" or reference == []:
        return {"scored": False, "metric": "no_reference", "score": None, "correct": None}
    ref = str(reference)
    if dataset == "ChartQA":
        value = relaxed_accuracy(output, ref)
        return {"scored": True, "metric": "chartqa_relaxed_accuracy", "score": value, "correct": value >= 0.999}
    if dataset == "TextVQA":
        value = vqa_accuracy(output, ref)
        return {"scored": True, "metric": "vqa_accuracy_single_ref_proxy", "score": value, "correct": value >= 0.999}
    if dataset in {"DocVQA", "InfographicVQA"}:
        value = anls(output, ref)
        return {"scored": True, "metric": "anls", "score": value, "correct": value >= 0.5}
    if dataset in {"OCRBench", "OCRBench_v2"}:
        exact = normalize_loose(output) == normalize_loose(ref)
        contained = normalize_loose(ref) in normalize_loose(output) if normalize_loose(ref) else False
        value = 1.0 if exact or contained else 0.0
        return {"scored": True, "metric": "ocr_normalized_exact_or_containment_proxy", "score": value, "correct": value >= 0.999}
    if dataset in {"AISHELL1_test", "FLEURS_zh", "FLEURS_en"}:
        asr_output = strip_asr_wrapper(output)
        value = cer(ref, asr_output) if dataset != "FLEURS_en" else wer(ref, asr_output)
        metric = "wer" if dataset == "FLEURS_en" else "cer"
        return {
            "scored": True,
            "metric": metric,
            "score": value,
            "correct": None,
            "lower_is_better": True,
            "asr_wrapper_present": asr_output != output.strip(),
            "output_used": asr_output[:200],
        }
    if dataset == "ESC50":
        value = contains_match(output, ref)
        return {"scored": True, "metric": "keyword_accuracy", "score": value, "correct": value >= 0.999}
    if dataset == "MMAU_test_mini":
        expected_letter = extract_choice_letter(ref)
        got_letter = extract_choice_letter(output)
        text_hit = contains_match(output, ref)
        correct = (expected_letter is not None and got_letter == expected_letter) or text_hit >= 0.999
        return {"scored": expected_letter is not None, "metric": "mc_letter_or_text", "expected": expected_letter, "got": got_letter, "score": 1.0 if correct else 0.0, "correct": correct}
    if dataset == "VoiceBench/sd-qa":
        value = vqa_accuracy(output, ref)
        return {"scored": True, "metric": "voicebench_sdqa_accuracy_proxy", "score": value, "correct": value >= 0.999}
    if dataset == "VoiceBench/wildvoice":
        return {
            "scored": False,
            "metric": "unscored_voicebench_wildvoice_official_judge_missing",
            "score": None,
            "correct": None,
            "reason": "VoiceBench wildvoice uses an LLM judge that is not installed",
        }
    if dataset == "AVQA":
        options = list(row.get("options") or [])
        try:
            expected_index = int(reference)
        except (TypeError, ValueError):
            expected_index = None
        got_index = option_index_from_text(output, options)
        correct = expected_index is not None and got_index == expected_index
        return {"scored": expected_index is not None, "metric": "avqa_accuracy", "expected": expected_index, "got": got_index, "score": 1.0 if correct else 0.0, "correct": correct}
    if dataset == "MVBench":
        options = list(row.get("options") or [])
        got_index = option_index_from_text(output, options)
        expected_index = option_index_from_text(ref, options)
        text_hit = vqa_accuracy(output, ref)
        correct = (expected_index is not None and got_index == expected_index) or text_hit >= 0.999
        return {"scored": True, "metric": "mvbench_accuracy_proxy", "expected": expected_index, "got": got_index, "score": 1.0 if correct else 0.0, "correct": correct}
    if dataset == "Video-MME":
        expected = extract_choice_letter(ref)
        got = extract_choice_letter(output)
        correct = expected is not None and got == expected
        return {"scored": expected is not None, "metric": "videomme_accuracy", "expected": expected, "got": got, "score": 1.0 if correct else 0.0, "correct": correct}
    if dataset == "StreamingBench":
        options = row.get("options")
        if isinstance(options, str):
            try:
                import ast

                options = ast.literal_eval(options)
            except (ValueError, SyntaxError):
                options = None
        if isinstance(options, (list, tuple)) and options and extract_choice_letter(ref):
            expected = extract_choice_letter(ref)
            got = extract_choice_letter(output)
            correct = expected is not None and got == expected
            return {
                "scored": True,
                "metric": "streamingbench_mc_letter_accuracy",
                "expected": expected,
                "got": got,
                "score": 1.0 if correct else 0.0,
                "correct": correct,
            }
        value = vqa_accuracy(output, ref)
        if value < 0.999 and ref.strip() and ref.strip() in output:
            value = 1.0
        return {"scored": True, "metric": "streamingbench_normalized_match_proxy", "score": value, "correct": value >= 0.999}
    return {
        "scored": False,
        "metric": f"unscored_{dataset}",
        "score": None,
        "correct": None,
        "reason": "no frozen scorer / no reference",
    }


def score_media_row_extracted(row: dict[str, Any], output: str) -> dict[str, Any]:
    """Score the answer-after-marker extraction; keep the raw output outside."""
    extracted = extract_final_answer(output)
    score = dict(score_media_row(row, extracted))
    score["answer_extracted"] = extracted[:200]
    score["metric"] = f"{score.get('metric')}_answer_extracted"
    return score


def percentile(values: Iterable[float], p: float) -> float | None:
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    rank = (len(data) - 1) * p / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return data[lower]
    return data[lower] * (upper - rank) + data[upper] * (rank - lower)


def _latency_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    ttft = [r.get("ttft_visible_ms") for r in records if r.get("ttft_visible_ms") is not None]
    tpot = [r.get("tpot_usage_proxy_ms") for r in records if r.get("tpot_usage_proxy_ms") is not None]
    e2e = [r.get("e2e_last_text_ms") for r in records if r.get("e2e_last_text_ms") is not None]
    return {
        "ttft_ms_mean": statistics.fmean(ttft) if ttft else None,
        "ttft_ms_p50": percentile(ttft, 50),
        "ttft_ms_p90": percentile(ttft, 90),
        "ttft_ms_p95": percentile(ttft, 95),
        "ttft_ms_p99": percentile(ttft, 99),
        "tpot_ms_p50": percentile(tpot, 50),
        "tpot_ms_p95": percentile(tpot, 95),
        "e2e_ms_p50": percentile(e2e, 50),
        "e2e_ms_p95": percentile(e2e, 95),
    }


def summarize(records: list[dict[str, Any]], group_key: str = "dataset") -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get(group_key) or "unknown")].append(record)
    by_group: dict[str, Any] = {}
    for name, rows in sorted(groups.items()):
        ok = [r for r in rows if r.get("status") == "OK"]
        scored = [r for r in rows if (r.get("score") or {}).get("scored")]
        labeled = [r for r in scored if (r.get("score") or {}).get("correct") is not None]
        correct = [r for r in labeled if (r.get("score") or {}).get("correct") is True]
        numeric_scores = [
            float((r.get("score") or {}).get("score"))
            for r in scored
            if isinstance((r.get("score") or {}).get("score"), (int, float))
            and not (r.get("score") or {}).get("lower_is_better")
        ]
        numeric_errors = [
            float((r.get("score") or {}).get("score"))
            for r in scored
            if isinstance((r.get("score") or {}).get("score"), (int, float))
            and (r.get("score") or {}).get("lower_is_better")
        ]
        info = {
            "n": len(rows),
            "ok": len(ok),
            "failed": sum(1 for r in rows if r.get("status") in {"ERROR", "INCOMPLETE"}),
            "status_counts": dict(Counter(r.get("status") for r in rows)),
            "scored": len(scored),
            "labeled": len(labeled),
            "correct": len(correct),
            "accuracy": (len(correct) / len(labeled)) if labeled else None,
            "score_mean": statistics.fmean(numeric_scores) if numeric_scores else None,
            "error_rate_mean": statistics.fmean(numeric_errors) if numeric_errors else None,
            "had_think": sum(1 for r in rows if r.get("had_think")),
            "finish_reason_counts": dict(Counter(r.get("finish_reason") for r in rows)),
            **_latency_stats(ok),
        }
        by_group[name] = info
    totals = {
        "n": len(records),
        "ok": sum(1 for r in records if r.get("status") == "OK"),
        "failed": sum(1 for r in records if r.get("status") in {"ERROR", "INCOMPLETE"}),
        "skipped": sum(1 for r in records if str(r.get("status", "")).startswith("SKIPPED")),
        "scored": sum(1 for r in records if (r.get("score") or {}).get("scored")),
        "correct": sum(1 for r in records if (r.get("score") or {}).get("correct") is True),
    }
    attempted = totals["n"] - totals["skipped"]
    totals["request_success_rate"] = (totals["ok"] / attempted) if attempted else None
    return {"totals": totals, "by_group": by_group}


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_markdown_table(path: Path, title: str, summary: dict[str, Any]) -> None:
    lines = [
        f"# {title}",
        "",
        "| group | n | OK | failed | skipped | scored | correct | acc | mean score | CER/WER | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in summary["by_group"].items():
        skipped = sum(v for k, v in info["status_counts"].items() if k.startswith("SKIPPED"))
        is_error_metric = info["error_rate_mean"] is not None
        correct = "—" if is_error_metric else info["correct"]
        accuracy = "—" if is_error_metric or info["accuracy"] is None else info["accuracy"]
        lines.append(
            f"| {name} | {info['n']} | {info['ok']} | {info['failed']} | {skipped} | {info['scored']} | {correct} | "
            f"{accuracy} | "
            f"{info['score_mean'] if info['score_mean'] is not None else '—'} | "
            f"{info['error_rate_mean'] if info['error_rate_mean'] is not None else '—'} | "
            f"{info['ttft_ms_p50'] if info['ttft_ms_p50'] is not None else '—'} | "
            f"{info['ttft_ms_p95'] if info['ttft_ms_p95'] is not None else '—'} | "
            f"{info['tpot_ms_p50'] if info['tpot_ms_p50'] is not None else '—'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class JsonlAppender:
    """Append-only JSONL with fsync; resume is keyed by sample_id."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = set()
        if self.path.exists():
            # Drop a partially written trailing line before appending again.
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):
                last_newline = data.rfind(b"\n")
                self.path.write_bytes(data[: last_newline + 1] if last_newline >= 0 else b"")
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sample_id = record.get("sample_id")
                    if sample_id:
                        self.done.add(str(sample_id))
        self.handle = self.path.open("a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self.handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        sample_id = record.get("sample_id")
        if sample_id:
            self.done.add(str(sample_id))

    def close(self) -> None:
        self.handle.close()
