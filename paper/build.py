"""Build Paper 1: figures → paper1_en.docx, paper1_ru.docx (pandoc).

Run from the repo root: ``python paper/build.py``. Requires pandoc on PATH.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    subprocess.run([sys.executable, str(HERE / "make_figures.py")], check=True)
    for lang in ("en", "ru"):
        src, out = HERE / f"paper1_{lang}.md", HERE / f"paper1_{lang}.docx"
        subprocess.run(["pandoc", str(src), "-o", str(out), f"--resource-path={HERE}"], check=True, cwd=HERE)
        print(f"→ {out.relative_to(HERE.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
