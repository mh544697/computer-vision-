#!/usr/bin/env python3
"""Score the stitcher on photo sets with known geometry (tools/make_views.py).

  python evaluate.py data/set*           # every folder needs a truth.json
  python evaluate.py data/set* --orb     # also run with ORB features

Per set: is the detected left-to-right order exactly right, was the unrelated
photo (if any) rejected, focal-length error, mean error of the rotation
between neighbouring shots (from panorama positions, in degrees), alignment
RMS of all inlier matches in the panorama (px), and run time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from panorama import Stitcher
from panorama.geometry import apply, to_cylinder


def score(folder: Path, features: str):
    truth = json.loads((folder / "truth.json").read_text())
    files = sorted(p.name for p in folder.glob("IMG_*.jpg"))
    imgs = [cv2.imread(str(folder / f)) for f in files]
    t0 = time.perf_counter()
    res = Stitcher(features=features).stitch(imgs)
    dt = time.perf_counter() - t0
    reg = res.registration
    order = [files[k] for k in reg.order]
    distractor = truth.get("distractor")
    rejected = None if distractor is None else files.index(distractor) in reg.discarded
    # neighbour rotations from panorama x positions of the image centres
    s = min(1.0, 2000 / max(imgs[0].shape[:2]))
    yaw = {}
    for k in reg.order:
        h, w = imgs[k].shape[:2]
        c = np.array([[w * s / 2, h * s / 2]])
        if reg.projection == "plane":
            x = apply(reg.transforms[k], c)[0, 0]
            yaw[files[k]] = np.degrees(np.arctan((x - w * s / 2) / reg.focal))
        else:
            x = apply(reg.transforms[k], to_cylinder(c, reg.focal, c[0]))[0, 0]
            yaw[files[k]] = np.degrees(x / reg.focal)
    true_yaw = {sh["file"]: sh["yaw_deg"] for sh in truth["shots"]}
    seq = truth["order_left_to_right"]
    d_err = [abs((yaw[b] - yaw[a]) - (true_yaw[b] - true_yaw[a])) for a, b in zip(seq, seq[1:]) if a in yaw and b in yaw]
    return dict(set=folder.name, features=features, n=len(truth["shots"]), overlap=truth["overlap"],
                order_ok=order == seq, distractor_rejected=rejected,
                focal_err_pct=100 * abs(reg.focal * (1 / s) - truth["focal_px"]) / truth["focal_px"],
                yaw_err_deg=float(np.mean(d_err)) if d_err else float("nan"),
                rms_px=reg.rms_after, projection=reg.projection, seconds=dt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--orb", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    rows = []
    for feat in (["sift", "orb"] if a.orb else ["sift"]):
        for f in a.folders:
            try:
                rows.append(score(f, feat))
            except Exception as e:  # report failures as failures, keep going
                rows.append(dict(set=f.name, features=feat, error=str(e)))
    print(f"{'set':10s} {'feat':4s} {'n':>2s} {'ovl':>4s} {'order':>5s} {'distr.':>6s} {'f err':>6s} {'yaw err':>7s} {'RMS':>5s} {'proj':>5s} {'time':>5s}")
    for r in rows:
        if "error" in r:
            print(f"{r['set']:10s} {r['features']:4s} FAILED: {r['error']}")
            continue
        dis = "-" if r["distractor_rejected"] is None else ("yes" if r["distractor_rejected"] else "NO")
        print(f"{r['set']:10s} {r['features']:4s} {r['n']:2d} {r['overlap']:4.1f} {'yes' if r['order_ok'] else 'NO':>5s} {dis:>6s} "
              f"{r['focal_err_pct']:5.1f}% {r['yaw_err_deg']:6.2f}d {r['rms_px']:5.2f} {r['projection'][:5]:>5s} {r['seconds']:4.1f}s")
    for feat in sorted({r["features"] for r in rows}):
        ok = [r for r in rows if r["features"] == feat and "error" not in r]
        allr = [r for r in rows if r["features"] == feat]
        dis = [r for r in ok if r["distractor_rejected"] is not None]
        print(f"\n{feat.upper()}: order correct {sum(r['order_ok'] for r in ok)}/{len(allr)}, "
              f"distractor rejected {sum(r['distractor_rejected'] for r in dis)}/{len(dis)}, "
              f"median focal error {np.median([r['focal_err_pct'] for r in ok]):.1f}%, "
              f"mean neighbour-rotation error {np.nanmean([r['yaw_err_deg'] for r in ok]):.2f} deg, "
              f"mean RMS {np.mean([r['rms_px'] for r in ok]):.2f} px, mean time {np.mean([r['seconds'] for r in ok]):.1f}s")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
