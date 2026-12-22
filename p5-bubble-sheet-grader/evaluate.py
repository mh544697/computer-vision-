#!/usr/bin/env python3
"""Score the grader against the truth written by tools/make_filled.py.

  python evaluate.py --template samples/quiz1.json data/class1 [data/class2 ...]

The key safety number is the SILENT ERROR rate: questions where the grader
gave a definite reading (a letter, or blank) that differs from what the
student meant, without asking for review. A review flag on a messy mark is
the desired behaviour, not an error; its cost is the review rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from omr.grader import GradeConfig, read_sheet
from omr.template import Template

# what counts as a correct reading for each kind of mark
ACCEPT = {
    "answer": lambda r, a: r == a,
    "blank": lambda r, a: r == "",
    "erased": lambda r, a: r in (a, "?"),       # the new answer, or a request to check
    "multiple": lambda r, a: r == "*",
    "faint": lambda r, a: r in ("?", a),
    "tick": lambda r, a: r in ("?", a),
    "partial": lambda r, a: r in ("?", a),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    t = Template.load(a.template)
    cfg = GradeConfig()
    per_cat = {}
    sheets = silent_sheets = id_ok = upside = upside_ok = failed = 0
    flagged = total_q = silent = 0
    fac_err = []
    for folder in a.folders:
        truth = json.loads((folder / "truth.json").read_text())
        key = truth["key"]
        got_all, meant_all = [], []
        for st in truth["students"]:
            sheets += 1
            try:
                res = read_sheet(cv2.imread(str(folder / "photos" / st["file"])), t, cfg)
            except RuntimeError:
                failed += 1
                continue
            id_ok += res.student_id == st["student_id"]
            upside += st["upside_down"]
            upside_ok += st["upside_down"] and res.student_id == st["student_id"]
            sheet_silent = 0
            for q, (r, ans, cat) in enumerate(zip(res.responses, st["intended"], st["category"])):
                ok = ACCEPT[cat](r, ans)
                is_flag = r in ("*", "?")
                d = per_cat.setdefault(cat, {"n": 0, "ok": 0, "flagged": 0, "silent": 0})
                d["n"] += 1
                d["ok"] += ok
                d["flagged"] += is_flag
                d["silent"] += (not ok) and not is_flag
                total_q += 1
                flagged += is_flag
                silent += (not ok) and not is_flag
                sheet_silent += (not ok) and not is_flag
            silent_sheets += sheet_silent > 0
            got_all.append(res.responses)
            meant_all.append(st["intended"])
        if got_all:
            k = np.array(list(key))
            fac_err += list(np.abs((np.array(got_all) == k).mean(0) - (np.array(meant_all) == k).mean(0)))

    print(f"{'mark kind':10s} {'n':>6s} {'read OK':>8s} {'flagged':>8s} {'SILENT':>7s}")
    for cat in ("answer", "blank", "erased", "multiple", "partial", "faint", "tick"):
        if cat in per_cat:
            d = per_cat[cat]
            print(f"{cat:10s} {d['n']:6d} {100 * d['ok'] / d['n']:7.1f}% {100 * d['flagged'] / d['n']:7.1f}% {d['silent']:7d}")
    print(f"\nsheets {sheets} (failed to read: {failed}), student ID exact {id_ok}/{sheets - failed}, "
          f"upside-down photos read correctly {upside_ok}/{upside}")
    print(f"questions {total_q}: silent errors {silent} ({100 * silent / max(1, total_q):.2f}%), "
          f"sent to review {flagged} ({100 * flagged / max(1, total_q):.1f}%), "
          f"sheets with any silent error {silent_sheets}/{sheets - failed}")
    print(f"item facility: mean |measured - true| = {np.mean(fac_err):.3f} (max {np.max(fac_err):.3f})")
    if a.json:
        a.json.write_text(json.dumps(dict(per_category=per_cat, sheets=sheets, failed=failed, id_ok=id_ok,
                                          questions=total_q, silent=silent, flagged=flagged,
                                          silent_sheets=silent_sheets, facility_mae=float(np.mean(fac_err))), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
