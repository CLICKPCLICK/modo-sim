# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Figure provenance (issue #485) and meaningful alt text on docs images (issue #649)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_figures as cf  # noqa: E402


def test_registry_is_complete_and_consistent():
    assert cf.problems(cf.load_registry(), cf.committed_figures()) == []


def test_a_figure_without_a_script_fails():
    reg = cf.load_registry()
    figs = cf.committed_figures() + ["docs/assets/new_plot.png"]
    assert any("new_plot.png: no entry" in p for p in cf.problems(reg, figs))


def test_a_data_figure_needs_an_existing_script_and_inputs():
    reg = {"docs/assets/friction_directions.png": {"kind": "data", "script": "scripts/missing.py",
                                                    "inputs": ["research/results/none_*.json"], "command": None}}
    probs = cf.problems(reg, ["docs/assets/friction_directions.png"])
    assert any("without an existing script" in p for p in probs)
    assert any("not found" in p for p in probs)


def test_gaps_name_an_issue_and_illustrations_a_reason():
    reg = {"docs/assets/friction_directions.png": {"kind": "gap"},
           "docs/assets/modo_four_tasks.gif": {"kind": "illustration"}}
    probs = cf.problems(reg, list(reg))
    assert any("open issue" in p for p in probs) and any("note" in p for p in probs)


def test_docs_images_have_meaningful_alt_text():
    assert cf.image_alt_problems() == []


def test_alt_text_check_accepts_markdown_html_and_reference_images(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(
        "[![Build status](badge.svg)](https://example.test/actions)\n"
        "![Architecture overview](assets/architecture.png \"A data-flow diagram\")\n"
        "![Training curves][curves]\n"
        "<IMG width=\"100%\" src=\"assets/hero.webp\" ALT=\"Robot pushing a block toward a goal\">\n"
        "<img\n  src=\"assets/camera.png\"\n  alt=\"Real and simulated camera views side by side\"\n>\n"
        "`![](assets/inline-example.png)`\n"
        "\\![](assets/escaped-example.png)\n"
        "```html\n<img src=\"assets/fenced-example.png\">\n![](assets/fenced-markdown.png)\n```\n"
        "\n[curves]: assets/curves.png\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "![A task reset state](assets/task.png)\n", encoding="utf-8"
    )
    assert cf.image_alt_problems(tmp_path) == []


def test_alt_text_check_rejects_empty_and_filename_alt_text(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(
        "![](assets/empty.png)\n"
        "![hero.png](assets/hero.png)\n"
        "![hero](assets/hero.png)\n"
        "![arch][arch]\n"
        "<img src=\"assets/no-alt.png\">\n"
        "<img alt=\"  \" src=\"assets/blank-alt.png\">\n"
        "<img src=\"assets/diagram.png\" alt=\"diagram\">\n"
        "\n[arch]: https://example.test/assets/arch.png\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "<img alt=\"cover\" src=\"../assets/cover.png\">\n", encoding="utf-8"
    )
    found = cf.image_alt_problems(tmp_path)
    assert len(found) == 8
    joined = "\n".join(found)
    for expected in ("empty.png", "hero.png", "no-alt.png", "blank-alt.png", "diagram.png", "cover.png"):
        assert expected in joined
    assert joined.count("missing or empty alt text") == 3
    assert joined.count("just repeats the image file name") == 5
    assert "docs/guide.md:1:1:" in joined


def test_alt_text_failures_fail_the_command(monkeypatch, capsys):
    monkeypatch.setattr(cf, "image_alt_problems", lambda: ["README.md:1:1: image has missing or empty alt text"])
    assert cf.main([]) == 1
    assert "README.md:1:1: image has missing or empty alt text" in capsys.readouterr().out
