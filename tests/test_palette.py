# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Plotting scripts share one colour-blind-safe palette, and every docs image has alt text (issue #179)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLOTS = sorted((ROOT / "benchmarks").glob("plot_*.py"))
HEX = re.compile(r"""["']#([0-9a-fA-F]{6})["']""")


def _saturated(hexcode: str) -> bool:
    """True for a real hue; near-greys (backgrounds, text, grids) may stay in the scripts."""
    rgb = [int(hexcode[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return max(rgb) - min(rgb) > 0.2      # chroma: dark navy text and light grey-blue backgrounds stay below


def test_plot_scripts_import_the_palette():
    assert PLOTS
    for p in PLOTS:
        src = p.read_text(encoding="utf-8")
        assert "import palette" in src, f"{p.name} does not import benchmarks/palette.py"
        hues = [h for h in HEX.findall(src) if _saturated(h)]
        assert not hues, f"{p.name} hard-codes colours {hues}; use benchmarks/palette.py"


def test_palette_is_okabe_ito():
    import importlib.util

    spec = importlib.util.spec_from_file_location("palette", ROOT / "benchmarks/palette.py")
    pal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pal)
    okabe_ito = {"#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"}
    assert set(pal.CATEGORICAL) == okabe_ito


def test_every_docs_image_has_alt_text():
    md = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    for f in md:
        text = f.read_text(encoding="utf-8")
        for m in re.finditer(r"!\[([^\]]*)\]\(", text):
            assert m.group(1).strip(), f"{f.relative_to(ROOT)}: image without alt text"
        for m in re.finditer(r"<img\b[^>]*>", text):
            alt = re.search(r'alt="([^"]*)"', m.group(0))
            assert alt and alt.group(1).strip(), f"{f.relative_to(ROOT)}: <img> without alt text"
