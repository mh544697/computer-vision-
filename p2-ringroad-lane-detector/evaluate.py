#!/usr/bin/env python3
"""Score the detector against ground truth from tools/make_dashcam.py.

  python evaluate.py data/day_1.mp4 data/night_1.mp4 ...
  python evaluate.py data/*.mp4 --ablation          # also run without temporal smoothing

Metrics per clip
  detected   frames where both lane lines are reported
  accurate   frames where both lines are within --tol px of the truth at the
             near and middle evaluation rows (the far row is reported separately:
             a straight-line model cannot follow curvature far ahead)
  err near/mid/far  mean |x_detected - x_true| in px at the three rows
  jitter     mean frame-to-frame change of the near-row error (px): how much the
             overlay shakes independently of the real motion
  offset MAE mean |offset_detected - offset_true| in metres
  warning    frame-level precision / recall of the departure warning, and the
             share of true departure events that triggered a warning
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from lanes import LaneConfig, LaneDetector


def events(flags):
    """[(start, end)] runs of True."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i))
            start = None
    return out


def score_clip(video: Path, cfg: LaneConfig, tol: float):
    gt = json.loads(video.with_suffix(".json").read_text())
    det = LaneDetector(cfg)
    cap = cv2.VideoCapture(str(video))
    rows = list(gt["frames"][0]["rows"].keys())  # near/mid/far are the last/middle/first keys
    near, mid, far = rows[2], rows[1], rows[0]
    errs = {r: [] for r in rows}
    both, accurate, near_err_series, off_err = 0, 0, [], []
    warn_pred, warn_true = [], []
    for g in gt["frames"]:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.process(frame)
        warn_pred.append(res.departure in ("left", "right"))
        warn_true.append(g["departure"] != "none")
        if res.left is None or res.right is None:
            near_err_series.append(np.nan)
            continue
        both += 1
        e = {}
        for r in rows:
            y = g["rows"][r]["y"]
            e[r] = max(abs(res.left.x(y) - g["rows"][r]["left"]), abs(res.right.x(y) - g["rows"][r]["right"]))
            errs[r].append(e[r])
        accurate += e[near] <= tol and e[mid] <= tol
        near_err_series.append(res.left.x(g["rows"][near]["y"]) - g["rows"][near]["left"])
        if res.offset_m is not None:
            off_err.append(abs(res.offset_m - g["offset_m"]))
    n = len(warn_true)
    s = np.array(near_err_series, float)
    d = np.abs(np.diff(s))
    wp, wt = np.array(warn_pred), np.array(warn_true)
    tp = int((wp & wt).sum())
    ev = events(wt)
    hit = sum(wp[a:b].any() for a, b in ev)
    return dict(
        clip=video.name, night=gt["meta"]["night"], frames=n,
        detected=both / n, accurate=accurate / n,
        err_near=float(np.mean(errs[near])) if errs[near] else np.nan,
        err_mid=float(np.mean(errs[mid])) if errs[mid] else np.nan,
        err_far=float(np.mean(errs[far])) if errs[far] else np.nan,
        jitter=float(np.nanmean(d)) if np.isfinite(d).any() else np.nan,
        offset_mae=float(np.mean(off_err)) if off_err else np.nan,
        warn_precision=tp / max(1, int(wp.sum())), warn_recall=tp / max(1, int(wt.sum())),
        events=f"{hit}/{len(ev)}",
    )


def print_table(results, title):
    print(f"\n{title}")
    hdr = f"{'clip':16s} {'light':5s} {'detected':>8s} {'accurate':>8s} {'near':>6s} {'mid':>6s} {'far':>6s} {'jitter':>6s} {'offMAE':>6s} {'warnP':>6s} {'warnR':>6s} {'events':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['clip']:16s} {'night' if r['night'] else 'day':5s} {100 * r['detected']:7.1f}% {100 * r['accurate']:7.1f}% "
              f"{r['err_near']:6.1f} {r['err_mid']:6.1f} {r['err_far']:6.1f} {r['jitter']:6.2f} {r['offset_mae']:6.3f} "
              f"{100 * r['warn_precision']:5.0f}% {100 * r['warn_recall']:5.0f}% {r['events']:>6s}")
    for name, sel in (("day", [r for r in results if not r["night"]]), ("night", [r for r in results if r["night"]])):
        if sel:
            print(f"{'mean ' + name:16s} {'':5s} {100 * np.mean([r['detected'] for r in sel]):7.1f}% "
                  f"{100 * np.mean([r['accurate'] for r in sel]):7.1f}% "
                  f"{np.mean([r['err_near'] for r in sel]):6.1f} {np.mean([r['err_mid'] for r in sel]):6.1f} "
                  f"{np.mean([r['err_far'] for r in sel]):6.1f} {np.mean([r['jitter'] for r in sel]):6.2f} "
                  f"{np.mean([r['offset_mae'] for r in sel]):6.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--tol", type=float, default=15.0, help="px tolerance for 'accurate'")
    ap.add_argument("--ablation", action="store_true", help="also evaluate with smoothing switched off")
    ap.add_argument("--json", type=Path, help="write all numbers to this file")
    a = ap.parse_args(argv)
    res = [score_clip(v, LaneConfig(), a.tol) for v in a.videos]
    print_table(res, f"Full pipeline (tolerance {a.tol:.0f} px; errors in px at the near/mid/far rows)")
    out = {"smoothed": res}
    if a.ablation:
        cfg = LaneConfig(smooth_alpha=1.0, smooth_beta=0.0, max_missing=0, max_jump_frac=10.0)
        raw = [score_clip(v, cfg, a.tol) for v in a.videos]
        print_table(raw, "Ablation: no temporal smoothing")
        out["raw"] = raw
    if a.json:
        a.json.write_text(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
