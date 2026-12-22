#!/usr/bin/env python3
"""Score the counter against ground truth from tools/make_coins.py, with ablations.

  python evaluate.py data/heldout data/tilted --calib out/calibration.json

For each folder (photos/ + gt/) and each variant of the pipeline:
  detection recall / precision, denomination accuracy (on detected coins),
  photos whose total value is exactly right, and diameter error in mm.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from coins.counter import Config, count_coins
from coins.denominations import load_spec


def score(root: Path, cfg: Config, spec):
    tp = fp = fn = correct = totals_ok = n = 0
    derr = []
    for f in sorted((root / "photos").glob("*.jpg")):
        gt = json.loads((root / "gt" / f"{f.stem}.json").read_text())
        n += 1
        try:
            res = count_coins(cv2.imread(str(f)), spec, cfg)
        except RuntimeError:
            fn += len(gt["coins"])
            continue
        used = set()
        for g in gt["coins"]:
            d = [np.linalg.norm(c.centre - np.array(g["centre"])) for c in res.coins]
            k = int(np.argmin(d)) if d else -1
            if k >= 0 and d[k] < 0.5 * g["radius_px_approx"] and k not in used:
                used.add(k)
                tp += 1
                c = res.coins[k]
                correct += c.coin is not None and c.coin.key == g["key"]
                derr.append(c.diameter_mm - g["diameter_mm"])
            else:
                fn += 1
        fp += len(res.coins) - len(used)
        totals_ok += abs(res.total_egp - gt["total_egp"]) < 1e-6
    derr = np.array(derr)
    return dict(photos=n, coins=tp + fn, recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                accuracy=correct / max(1, tp), totals_ok=totals_ok / max(1, n),
                diam_bias=float(derr.mean()) if len(derr) else np.nan,
                diam_mae=float(np.abs(derr).mean()) if len(derr) else np.nan,
                diam_max=float(np.abs(derr).max()) if len(derr) else np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--calib", type=Path, help="calibration.json from count_coins.py --calibrate")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    spec = load_spec(legacy=True)
    base = Config()
    variants = [("full pipeline", base),
                ("without colour check", replace(base, use_colour=False)),
                ("without rectification", replace(base, rectify=False))]
    if a.calib:
        variants.append(("+ one-photo calibration", replace(base, **json.loads(a.calib.read_text()))))
    out = {}
    for folder in a.folders:
        print(f"\n{folder}")
        print(f"  {'variant':24s} {'recall':>7s} {'precis.':>7s} {'denom.':>7s} {'totals':>7s} {'bias mm':>8s} {'MAE mm':>7s} {'max mm':>7s}")
        for name, cfg in variants:
            r = score(folder, cfg, spec)
            out.setdefault(str(folder), {})[name] = r
            print(f"  {name:24s} {100 * r['recall']:6.1f}% {100 * r['precision']:6.1f}% {100 * r['accuracy']:6.1f}% "
                  f"{100 * r['totals_ok']:6.1f}% {r['diam_bias']:+8.2f} {r['diam_mae']:7.2f} {r['diam_max']:7.2f}")
        print(f"  ({r['photos']} photos, {r['coins']} coins)")
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
