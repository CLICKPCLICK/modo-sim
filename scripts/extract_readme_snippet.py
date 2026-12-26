# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Extract the README quickstart code (between the smoke markers) into one Python file, or run it.

    python scripts/extract_readme_snippet.py --out quickstart.py   # write it
    python scripts/extract_readme_snippet.py --run                 # run it in this interpreter

The docs smoke workflow runs it from a clean install, so the README's promise of a five-minute start is tested
against the README text itself, not a copy.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def snippet(readme: Path = README) -> str:
    text = readme.read_text(encoding="utf-8")
    m = re.search(r"<!-- smoke:start[^>]*-->(.*?)<!-- smoke:end -->", text, re.S)
    if not m:
        raise SystemExit("README has no <!-- smoke:start --> ... <!-- smoke:end --> section")
    blocks = re.findall(r"```python\n(.*?)```", m.group(1), re.S)
    if not blocks:
        raise SystemExit("the smoke section has no python code block")
    return "\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--run", action="store_true")
    a = p.parse_args(argv)
    code = snippet()
    if a.out:
        a.out.write_text(code, encoding="utf-8")
        print(f"wrote {a.out} ({code.count(chr(10))} lines)")
    else:
        exec(compile(code, "README quickstart", "exec"), {"__name__": "__main__"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
