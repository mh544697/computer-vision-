#!/usr/bin/env python3
"""Score court registration against ground truth from tools/make_court_views.py.

  python evaluate.py data/futsal data/basketball

Per photo: the mean and max distance (metres on the court) between where the
estimated and the true homography put every visible 1 m grid point, the
player-position error after projecting the true foot pixels through the
estimated homography, and the fit's own confidence score. A photo counts as
correct when the mean grid error is below --tol metres.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from court.register import register
from court.templates import COURTS


def grid_error(H_est, H_true, court, shape):
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.arange(-court.length / 2, court.length / 2 + 0.01, 1.0),
                         np.arange(-court.width / 2, court.width / 2 + 0.01, 1.0))
    P = np.c_[xs.ravel(), ys.ravel()]
    q = np.c_[P, np.ones(len(P))] @ H_true.T
    uv = q[:, :2] / q[:, 2:]
    vis = (q[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    back = np.c_[uv[vis], np.ones(vis.sum())] @ np.linalg.inv(H_est).T
    back = back[:, :2] / back[:, 2:]
    return np.linalg.norm(back - P[vis], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--tol", type=float, default=0.25)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    rows = []
    for folder in a.folders:
        for f in sorted((folder / "photos").glob("*.jpg")):
            gt = json.loads((folder / "gt" / f"{f.stem}.json").read_text())
            court = COURTS[gt["court"]](gt["length"], gt["width"])
            img = cv2.imread(str(f))
            t0 = time.perf_counter()
            fit = register(img, court)
            dt = time.perf_counter() - t0
            row = dict(set=folder.name, photo=f.name, court=court.name, seconds=round(dt, 2))
            if fit is None:
                row.update(ok=False, mean_m=np.nan, max_m=np.nan, player_m=np.nan, confidence=0.0)
            else:
                e = grid_error(fit.H, np.array(gt["H_court_to_image"]), court, img.shape)
                Hinv = np.linalg.inv(fit.H)
                pe = []
                for p in gt["players"]:
                    q = Hinv @ np.r_[p["image_xy"], 1.0]
                    pe.append(np.linalg.norm(q[:2] / q[2] - p["court_xy"]))
                row.update(ok=bool(e.mean() < a.tol), mean_m=float(e.mean()), max_m=float(e.max()),
                           player_m=float(np.mean(pe)) if pe else np.nan, confidence=fit.score)
            rows.append(row)
    print(f"{'set':12s} {'photo':14s} {'ok':>3s} {'mean m':>8s} {'max m':>8s} {'players m':>9s} {'conf':>5s} {'time':>5s}")
    for r in rows:
        print(f"{r['set']:12s} {r['photo']:14s} {'Y' if r['ok'] else 'n':>3s} {r['mean_m']:8.3f} {r['max_m']:8.3f} "
              f"{r['player_m']:9.3f} {r['confidence']:5.2f} {r['seconds']:5.1f}")
    print()
    for s in sorted({r["set"] for r in rows}):
        R = [r for r in rows if r["set"] == s]
        ok = [r for r in R if r["ok"]]
        print(f"{s}: correct {len(ok)}/{len(R)} ({100 * len(ok) / len(R):.0f}%), "
              f"median grid error of correct fits {np.median([r['mean_m'] for r in ok]) * 100 if ok else np.nan:.1f} cm, "
              f"player error {np.median([r['player_m'] for r in ok]) * 100 if ok else np.nan:.1f} cm, "
              f"mean time {np.mean([r['seconds'] for r in R]):.1f}s")
    conf_ok = [r["confidence"] for r in rows if r["ok"]]
    conf_bad = [r["confidence"] for r in rows if not r["ok"]]
    if conf_ok and conf_bad:
        thr = 0.5
        print(f"confidence: correct fits median {np.median(conf_ok):.2f}, wrong/failed median {np.median(conf_bad):.2f}; "
              f"at threshold {thr}: {sum(c >= thr for c in conf_ok)}/{len(conf_ok)} correct kept, "
              f"{sum(c < thr for c in conf_bad)}/{len(conf_bad)} wrong caught")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
