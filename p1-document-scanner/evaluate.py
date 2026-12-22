#!/usr/bin/env python3
"""Measure corner accuracy and rectification quality on a labelled set.

  python tools/make_synthetic.py --n 40 --out data/synthetic
  python evaluate.py data/synthetic

A detection counts as correct when every corner is within 1% of the image
diagonal (about 20 px on a 1600x1200 photo). Rectification quality is the
normalised cross-correlation between our flattened page and the clean
original, both in grayscale at the original's size.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner import detect_document, order_corners, warp_document


def ncc(a, b):
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="folder with photos/, gt/, clean/")
    ap.add_argument("--tol", type=float, default=0.01, help="corner tolerance as fraction of diagonal")
    ap.add_argument("--csv", type=Path, default=None)
    a = ap.parse_args(argv)

    rows = []
    for gt_path in sorted((a.root / "gt").glob("*.json")):
        name = gt_path.stem
        gt = json.loads(gt_path.read_text())
        img = cv2.imread(str(a.root / "photos" / f"{name}.jpg"))
        if gt["corners"] is None:  # empty desk: the right answer is "no document"
            det = detect_document(img)
            rows.append(dict(name=name, kind="empty", background=gt["background"], method=det.method,
                             refined=False, err_px_raw=np.nan, err_px=np.nan, err_pct_diag=np.nan,
                             ok=det.method == "none", ncc=np.nan, confidence=round(det.confidence, 3)))
            continue
        clean = cv2.imread(str(a.root / "clean" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        true = order_corners(np.array(gt["corners"]))
        diag = float(np.hypot(*img.shape[:2]))

        det_raw = detect_document(img, refine=False)
        det = detect_document(img, refine=True)
        err_raw = np.linalg.norm(det_raw.corners - true, axis=1).max()
        err = np.linalg.norm(det.corners - true, axis=1).max()

        page, _ = warp_document(img, det.corners)
        page = cv2.resize(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), clean.shape[::-1])
        rows.append(dict(name=name, kind=gt["kind"], background=gt["background"], method=det.method,
                         refined=det.refined, err_px_raw=round(float(err_raw), 2),
                         err_px=round(float(err), 2), err_pct_diag=round(100 * err / diag, 3),
                         ok=bool(err <= a.tol * diag), ncc=round(ncc(page, clean), 4),
                         confidence=round(det.confidence, 3)))

    if not rows:
        print("no ground truth found")
        return 1
    print(f"{'image':16s} {'kind':10s} {'bg':7s} {'method':10s} {'raw px':>7s} {'refined px':>10s} {'ok':>3s} {'NCC':>6s} {'conf':>5s}")
    for r in rows:
        print(f"{r['name']:16s} {r['kind']:10s} {r['background']:7s} {r['method']:10s} {r['err_px_raw']:7.1f} "
              f"{r['err_px']:10.1f} {'Y' if r['ok'] else 'n':>3s} {r['ncc']:6.3f} {r['confidence']:5.2f}")
    empty = [r for r in rows if r["kind"] == "empty"]
    rows = [r for r in rows if r["kind"] != "empty"]
    ok = [r for r in rows if r["ok"]]
    e_raw = np.array([r["err_px_raw"] for r in rows])
    e = np.array([r["err_px"] for r in rows])
    print("\nSummary")
    print(f"  images                : {len(rows)}")
    print(f"  success (<= {100 * a.tol:.1f}% diag) : {len(ok)}/{len(rows)} = {100 * len(ok) / len(rows):.1f}%")
    for kind in sorted({r["kind"] for r in rows}):
        kr = [r for r in rows if r["kind"] == kind]
        print(f"    {kind:18s}  : {sum(r['ok'] for r in kr)}/{len(kr)}")
    if empty:
        print(f"  empty desk -> 'none'  : {sum(r['ok'] for r in empty)}/{len(empty)}")
    print(f"  median max-corner err : {np.median(e_raw):.2f} px before refinement -> {np.median(e):.2f} px after")
    print(f"  mean NCC vs clean page: {np.mean([r['ncc'] for r in rows]):.3f} (successful only: "
          f"{np.mean([r['ncc'] for r in ok]) if ok else float('nan'):.3f})")
    by_m = {}
    for r in rows:
        by_m.setdefault(r["method"], []).append(r["ok"])
    print("  by method             : " + ", ".join(f"{m} {sum(v)}/{len(v)}" for m, v in by_m.items()))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  per-image results     : {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
