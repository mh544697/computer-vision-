#!/usr/bin/env python3
"""Generate a printable answer sheet and its layout file.

  python make_sheet.py --title "CSE381 Quiz 1" --questions 40 --options ABCDE --id-digits 6 -o sheets/quiz1
  -> sheets/quiz1.pdf (print at 100%, A4), sheets/quiz1.png, sheets/quiz1.json (layout for the grader)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from omr.template import make_layout, render


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title", default="CSE381 Quiz")
    ap.add_argument("--questions", type=int, default=40, help="up to 60")
    ap.add_argument("--options", default="ABCDE", help="option letters, 2 to 6")
    ap.add_argument("--id-digits", type=int, default=6, help="0 to 8 (0 = no ID block)")
    ap.add_argument("-o", "--out", type=Path, default=Path("sheet"))
    a = ap.parse_args(argv)
    if not 1 <= a.questions <= 60 or not 2 <= len(a.options) <= 6 or not 0 <= a.id_digits <= 8:
        ap.error("questions 1-60, 2-6 options, 0-8 ID digits")
    t = make_layout(a.title, a.questions, a.options, a.id_digits)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.save(a.out.with_suffix(".json"))
    img = render(t, ppm=12.0)  # ~300 dpi
    Image.fromarray(img).save(a.out.with_suffix(".png"))
    Image.fromarray(img).convert("RGB").save(a.out.with_suffix(".pdf"), resolution=12.0 * 25.4)
    print(f"wrote {a.out.with_suffix('.pdf')} (print on A4 at 100% / 'actual size'), "
          f"{a.out.with_suffix('.png')} and layout {a.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
