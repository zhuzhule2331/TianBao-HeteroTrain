"""CPU-only, evidence-first utilities for the TianBao HeteroTrain archive.

This package never imports torch, never allocates GPU memory, and never starts,
resumes, or kills a training process. Historical training code is reference-only.
"""

from .capacity import budget
from .claims import load_claims, load_metrics, summarize_claims
from .events import parse_records, coverage
from .archive import verify_archive
from .checkpoint import validate_manifest

__all__ = [
    "budget",
    "load_claims",
    "load_metrics",
    "summarize_claims",
    "parse_records",
    "coverage",
    "verify_archive",
    "validate_manifest",
]
