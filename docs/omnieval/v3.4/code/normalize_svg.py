#!/usr/bin/env python3
"""Strip trailing spaces from generated SVG lines, then parse-check XML."""
from __future__ import annotations
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def normalize(path: Path) -> tuple[int, str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    changed = sum(1 for line in lines if line != line.rstrip(" \t"))
    path.write_text("\n".join(line.rstrip(" \t") for line in lines) + "\n", encoding="utf-8")
    ET.parse(path)
    return changed, path.name


if __name__ == "__main__":
    total = 0
    for arg in sys.argv[1:]:
        changed, name = normalize(Path(arg))
        total += changed
        print(f"{name}: stripped {changed} trailing-space lines")
    print(f"total_stripped={total}")
