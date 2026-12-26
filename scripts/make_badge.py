# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Make a README badge ("Modo: worth N physics episodes", or Spearman) from a Fidelity result file.

    python scripts/make_badge.py result.json                    # PEE badge -> modo_badge.svg
    python scripts/make_badge.py result.json --metric spearman  # core Spearman (all policies with --all)
    python scripts/make_badge.py result.json --out docs/modo.svg

The badge is a small shields-style SVG written locally; no outside service is called and nothing is hosted.
The value comes from the result file only:

* ``pee``: ``summary.core.physics_episode_equivalent`` ("worth about N physics episodes"; "> N" when only a lower
  bound was measured);
* ``spearman``: ``summary.core.spearman`` (``--all``: ``summary.spearman``).

The same file always gives a byte-identical SVG. A missing field is an error that names the field, so a badge is
never made from a number the file does not hold.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

LABEL = "Modo"
COLOR_GOOD, COLOR_MID, COLOR_LOW, COLOR_INFO = "#2ea043", "#d29922", "#cf222e", "#3f51b5"


def _width(text: str) -> int:
    """Approximate text width in pixels for 11 px Verdana (as shields.io badges use)."""
    wide = set("MWmw@%")
    narrow = set("iIl.,:;|!'1() ")
    return int(sum(9 if c in wide else 4 if c in narrow else 7 for c in text) + 10)


def badge_text(result: dict, metric: str = "pee", all_policies: bool = False) -> tuple[str, str]:
    """``(message, colour)`` for the badge; raises KeyError naming the missing field."""
    s = result.get("summary") if isinstance(result, dict) else None
    if not isinstance(s, dict):
        raise KeyError("summary (not a Fidelity result file)")
    if metric == "pee":
        pee = (s.get("core") or {}).get("physics_episode_equivalent")
        if not isinstance(pee, dict):
            raise KeyError("summary.core.physics_episode_equivalent (files written before PEE existed have none; "
                           "use --metric spearman)")
        if pee.get("pee") is not None:
            n = pee["pee"]
            return f"worth {n:g} physics episodes", COLOR_INFO
        if pee.get("pee_lower_bound") is not None:
            return f"worth > {pee['pee_lower_bound']:g} physics episodes", COLOR_INFO
        raise KeyError("summary.core.physics_episode_equivalent.pee (and no pee_lower_bound)")
    key = "spearman" if all_policies else "core.spearman"
    v = s.get("spearman") if all_policies else (s.get("core") or {}).get("spearman")
    if v is None or (isinstance(v, float) and math.isnan(v)):
        raise KeyError(f"summary.{key}")
    colour = COLOR_GOOD if v >= 0.9 else COLOR_MID if v >= 0.7 else COLOR_LOW
    return f"Spearman {'' if all_policies else 'core '}{v:.2f}", colour


def svg(label: str, message: str, colour: str) -> str:
    """A flat shields-style badge as an SVG string (deterministic)."""
    lw, mw = _width(label), _width(message)
    w = lw + mw
    lab, msg = escape(label), escape(message)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="20" role="img" '
            f'aria-label="{lab}: {msg}">\n'
            f'<title>{lab}: {msg}</title>\n'
            f'<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
            f'<stop offset="1" stop-opacity=".1"/></linearGradient>\n'
            f'<clipPath id="r"><rect width="{w}" height="20" rx="3" fill="#fff"/></clipPath>\n'
            f'<g clip-path="url(#r)"><rect width="{lw}" height="20" fill="#555"/>'
            f'<rect x="{lw}" width="{mw}" height="20" fill="{colour}"/>'
            f'<rect width="{w}" height="20" fill="url(#s)"/></g>\n'
            f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
            f'font-size="11">'
            f'<text x="{lw / 2:.1f}" y="14">{lab}</text>'
            f'<text x="{lw + mw / 2:.1f}" y="14">{msg}</text></g>\n'
            f'</svg>\n')


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("result", type=Path, help="a Fidelity result JSON (modo-eval or fidelity.py)")
    p.add_argument("--metric", choices=["pee", "spearman"], default="pee")
    p.add_argument("--all", action="store_true", help="with --metric spearman: all policies instead of the core pool")
    p.add_argument("--label", default=LABEL, help="left-hand text")
    p.add_argument("--out", type=Path, default=Path("modo_badge.svg"))
    a = p.parse_args(argv)
    try:
        result = json.loads(a.result.read_text(encoding="utf-8"))
        message, colour = badge_text(result, a.metric, a.all)
    except (OSError, ValueError) as e:
        print(f"error: cannot read {a.result}: {e}")
        return 1
    except KeyError as e:
        print(f"error: {a.result} has no {e.args[0]}")
        return 1
    a.out.write_text(svg(a.label, message, colour), encoding="utf-8")
    print(f"wrote {a.out}: {a.label}: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
