#!/usr/bin/env python3
"""Generate 9 English publication-grade figures (300 DPI PNG + vector SVG) for
`sm90-h20-llm-perf-cookbook` English edition (`assets/figures/en/`).

Delegates directly to the unified bilingual engine in `generate_figures.py`
so Chinese and English figures share identical styling, layout, and typography.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_figures import generate_all


if __name__ == "__main__":
    generate_all("en")
