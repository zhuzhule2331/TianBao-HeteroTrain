"""Minimal NLTK-compatible shim for the vendored IFEval checker.

Only the three NLTK entry points used by google-research/instruction_following_eval
are implemented. Sentence splitting uses a deterministic punctuation regex rather
than the punkt model, because punkt data is not available offline. This deviation
is recorded in the P1 report.
"""
from __future__ import annotations

import re


class RegexpTokenizer:
    def __init__(self, pattern: str):
        self._pattern = re.compile(pattern)

    def tokenize(self, text: str) -> list[str]:
        return self._pattern.findall(text)


class _TokenizeModule:
    RegexpTokenizer = RegexpTokenizer

    @staticmethod
    def word_tokenize(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text)


class _PunktTokenizer:
    def tokenize(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [part for part in parts if part]


class _DataModule:
    @staticmethod
    def load(path: str):
        return _PunktTokenizer()


tokenize = _TokenizeModule()
data = _DataModule()


def word_tokenize(text: str) -> list[str]:
    return _TokenizeModule.word_tokenize(text)
