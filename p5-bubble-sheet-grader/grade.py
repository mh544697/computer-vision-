#!/usr/bin/env python3
"""Grade a folder of photographed answer sheets.

  python grade.py --template sheets/quiz1.json --key key.txt --folder scans/ -o results/

The key is either one line of letters ("ABDCE...") or a CSV with question,answer rows.
Outputs in results/:
  scores.csv          one row per sheet: student ID, score, %, responses, review flags
  item_analysis.csv   facility, discrimination, point-biserial, option counts, notes
  review.csv          every question that needs a human look (multiple / faint / partial marks)
  annotated/*.jpg     each sheet rectified, with correct / wrong / key / flagged bubbles marked
  item_analysis.png   facility vs discrimination chart
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from omr.analysis import item_analysis, kr20
from omr.grader import GradeConfig, read_sheet, score
from omr.template import Template

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_key(path: Path, t: Template) -> str:
    txt = path.read_text().strip()
    if "," in txt:
        rows = [r for r in csv.reader(txt.splitlines()) if r and r[0].strip().isdigit()]
        key = {int(r[0]): r[1].strip().upper() for r in rows}
        k = "".join(key.get(q + 1, "?") for q in range(t.n_questions))
    else:
        k = "".join(ch for ch in txt.upper() if ch.isalpha())
    if len(k) != t.n_questions or any(ch not in t.options for ch in k):
        raise SystemExit(f"key must give one of {t.options} for each of the {t.n_questions} questions (got {len(k)})")
    return k


def annotate(res, t: Template, key: str, ppm: float):
    img = cv2.cvtColor(res.rectified, cv2.COLOR_GRAY2BGR)
    r = int(t.bubble_r * ppm) + 3
    for q, opts in enumerate(t.questions):
        resp = res.responses[q]
        for o, (x, y) in enumerate(opts):
            c = (int(x * ppm), int(y * ppm))
            lab = t.options[o]
            if resp in ("*", "?") and res.fill[q, o] > 0.12:
                cv2.circle(img, c, r, (0, 140, 255), 3, cv2.LINE_AA)  # flagged: orange
            elif resp == lab:
                cv2.circle(img, c, r, (0, 180, 0) if lab == key[q] else (0, 0, 230), 3, cv2.LINE_AA)
            if lab == key[q] and resp != lab:
                cv2.circle(img, c, r + 3, (230, 120, 0), 2, cv2.LINE_AA)  # the correct answer: blue
    hdr = f"ID {res.student_id}   score {res.score}/{t.n_questions}"
    if res.flags:
        hdr += f"   REVIEW: {len(res.flags)}"
    cv2.rectangle(img, (0, 0), (img.shape[1], int(9 * ppm)), (255, 255, 255), -1)
    cv2.putText(img, hdr, (int(30 * ppm), int(7 * ppm)), cv2.FONT_HERSHEY_SIMPLEX, 0.22 * ppm,
                (0, 0, 200) if res.flags else (0, 120, 0), max(1, int(0.3 * ppm)), cv2.LINE_AA)
    return img


def chart(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = [r["facility"] for r in rows]
    D = [r["discrimination"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhspan(-1, 0, color="#f4cccc", alpha=0.6, lw=0)
    ax.axhspan(0, 0.2, color="#fce5cd", alpha=0.6, lw=0)
    ax.scatter(p, D, s=28, c="#1f4e79")
    for r in rows:
        if r["discrimination"] < 0.2:
            ax.annotate(f"Q{r['question']}", (r["facility"], r["discrimination"]), fontsize=8,
                        xytext=(4, 3), textcoords="offset points")
    ax.set(xlim=(0, 1.02), ylim=(min(-0.3, min(D) - 0.05), 1.02), xlabel="facility p (share correct)",
           ylabel="discrimination D (top 27% - bottom 27%)", title="Item analysis")
    ax.text(0.98, -0.06, "D < 0: check the key", fontsize=8, color="#990000", ha="right")
    ax.text(0.98, 0.14, "D < 0.2: weak item", fontsize=8, color="#b45f06", ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, default=Path("results"))
    ap.add_argument("--fill-hi", type=float, default=None)
    ap.add_argument("--fill-lo", type=float, default=None)
    a = ap.parse_args(argv)
    t = Template.load(a.template)
    key = load_key(a.key, t)
    cfg = GradeConfig()
    if a.fill_hi:
        cfg.fill_hi = a.fill_hi
    if a.fill_lo:
        cfg.fill_lo = a.fill_lo
    paths = list(a.images)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        ap.error("give sheet photos or --folder")
    (a.out / "annotated").mkdir(parents=True, exist_ok=True)

    all_resp, rows, review, used, ids = [], [], [], set(), {}
    for p in paths:
        try:
            res = read_sheet(cv2.imread(str(p)), t, cfg)
        except RuntimeError as e:
            print(f"{p.name:24s} FAILED: {e}")
            rows.append({"file": p.name, "student_id": "", "score": "", "percent": "", "flags": str(e)})
            review.append({"file": p.name, "student_id": "", "item": "whole sheet", "reason": str(e)})
            continue
        score(res, key)
        if any(r for r in res.responses):   # a blank sheet would distort the item statistics
            all_resp.append(res.responses)
        stem = p.stem
        while stem in used:            # same file name in two folders: keep both
            stem += "_"
        used.add(stem)
        if "?" not in res.student_id and res.student_id:
            ids.setdefault(res.student_id, []).append(p.name)
        cv2.imwrite(str(a.out / "annotated" / f"{stem}.jpg"), annotate(res, t, key, cfg.ppm), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"file": p.name, "student_id": res.student_id, "score": res.score,
                     "percent": round(100 * res.score / t.n_questions, 1),
                     "responses": "".join(r if r else "-" for r in res.responses),
                     "flags": " | ".join(res.flags)})
        for f in res.flags:
            item, _, why = f.partition(": ")
            review.append({"file": p.name, "student_id": res.student_id, "item": item, "reason": why})
        print(f"{p.name:24s} ID {res.student_id:>8s}  {res.score:3d}/{t.n_questions}"
              + (f"  review {len(res.flags)}: {'; '.join(res.flags[:3])}{' ...' if len(res.flags) > 3 else ''}" if res.flags else ""))

    for sid, files in ids.items():
        if len(files) > 1:              # two sheets, one student: a mis-bubbled ID or a re-scan
            print(f"WARNING: student ID {sid} appears on {len(files)} sheets: {', '.join(files)}")
            for fn in files:
                review.append({"file": fn, "student_id": sid, "item": "student ID",
                               "reason": f"same ID on {len(files)} sheets"})
    with open(a.out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "student_id", "score", "percent", "responses", "flags"])
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "review.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "student_id", "item", "reason"])
        w.writeheader()
        w.writerows(review)
    if len(all_resp) >= 5:
        ia = item_analysis(all_resp, key, t.options)
        with open(a.out / "item_analysis.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ia[0]))
            w.writeheader()
            w.writerows(ia)
        chart(ia, a.out / "item_analysis.png")
        scores = np.array([sum(r == k for r, k in zip(resp, key)) for resp in all_resp])
        print(f"\n{len(all_resp)} sheets in the statistics (blank sheets left out): mean {scores.mean():.1f}/{t.n_questions}, "
              f"median {np.median(scores):.0f}, KR-20 reliability {kr20(all_resp, key):.2f}")
        if len(all_resp) < 20:
            print("  (item statistics are noisy below ~20 sheets: the top/bottom 27% groups are tiny)")
        for r in ia:
            if "NEGATIVE" in r["notes"]:
                print(f"  Q{r['question']}: {r['notes']}  (p={r['facility']}, D={r['discrimination']})")
        print(f"  (all per-question notes in {a.out / 'item_analysis.csv'})")
    print(f"{len(review)} item(s) need review -> {a.out / 'review.csv'}\nresults -> {a.out}/")
    return 0 if any(r.get("score") != "" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
