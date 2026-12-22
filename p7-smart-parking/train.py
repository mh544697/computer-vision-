#!/usr/bin/env python3
"""Train the per-bay occupancy classifier on a labelled clip.

  python train.py data/day1/day.mp4 --lot out/lot.json --truth data/day1/day.json \\
                  --empty data/day1/empty.jpg -o models/occupancy.json

The truth file lists, for every frame, a 0/1 per bay ("occupied": ["0110...", ...]), the
format tools/make_carpark.py writes. For your own car park, label about one frame every
10 minutes for a day or two (one "0110..." string per frame, in bay order) and pass --stride.
Writes one file with
  base        logistic regression on the 8 reference-free features
  with_empty  the same + the 2 features comparing each bay with the empty-lot photo
  thresholds  the best single threshold for the edge-density and MOG2 baselines
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from parking.lot import Lot
from parking.occupancy import REF_FEATURES, LinearModel, Mog2Bays, best_threshold
from parking.pipeline import FeatureExtractor, frames, save_models


def load_truth(path, n_bays):
    d = json.loads(Path(path).read_text())
    Y = np.array([[int(c) for c in r] for r in d["occupied"]], np.uint8)
    if Y.shape[1] != n_bays:
        raise SystemExit(f"truth has {Y.shape[1]} bays per frame, the lot has {n_bays}")
    return Y


def extract(video, lot, ref_frame, empty, stride=1, mog=True):
    fx = FeatureExtractor(lot, ref_frame, empty)
    mog2 = Mog2Bays(lot) if mog else None
    X, M, idx = [], [], []
    for i, f in enumerate(frames(video)):
        if mog2 is not None:                     # MOG2 must see every frame to keep its model
            sh = fx.stab.shift(f) if fx.stab else (0.0, 0.0)
            m = mog2.scores(f, sh)
        if i % stride:
            continue
        x, _, _ = fx(f)
        X.append(x)
        M.append(m if mog2 is not None else np.zeros(len(lot.bays)))
        idx.append(i)
    return np.stack(X), np.stack(M), np.array(idx), fx


def sources(a):
    """(video, truth, empty, reference) per training clip: folders in the generator's layout,
    or one video with --truth/--empty/--reference."""
    out = []
    for src in a.inputs:
        if src.is_dir() and (src / "day.mp4").exists():
            out.append((src / "day.mp4", src / "day.json", src / "empty.jpg" if (src / "empty.jpg").exists() else None,
                        src / "first.jpg" if (src / "first.jpg").exists() else None))
        else:
            if not a.truth:
                raise SystemExit("a video or folder of frames needs --truth (or give a folder with day.mp4 + day.json)")
            out.append((src, a.truth, a.empty, a.reference))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="day folders (day.mp4, day.json, empty.jpg) or one video")
    ap.add_argument("--lot", type=Path, required=True)
    ap.add_argument("--truth", type=Path, help="truth JSON for a single video")
    ap.add_argument("--empty", type=Path, help="photo of the lot with (nearly) no cars")
    ap.add_argument("--reference", type=Path, help="the frame the bays were defined on (default: first frame)")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    ap.add_argument("-o", "--out", type=Path, default=Path("models/occupancy.json"))
    a = ap.parse_args(argv)
    lot = Lot.load(a.lot)
    Xs, Ms, ys, fx, replaced = [], [], [], None, []
    srcs = sources(a)
    use_empty = all(e is not None for _, _, e, _ in srcs)
    for video, truth, empty_p, ref_p in srcs:
        ref = lot.reference_image()
        if ref is None:
            ref = cv2.imread(str(ref_p)) if ref_p else next(frames(video))
        empty = cv2.imread(str(empty_p)) if (use_empty and empty_p) else None
        Y = load_truth(truth, len(lot.bays))
        X, M, idx, fx = extract(video, lot, ref, empty, a.stride)
        Xs.append(X.reshape(-1, X.shape[-1]))
        Ms.append(M.ravel())
        ys.append(Y[idx].ravel())
        replaced += fx.ref_replaced
        print(f"  {video}: {len(idx)} frames", flush=True)
    Xf, y, M = np.concatenate(Xs), np.concatenate(ys), np.concatenate(Ms)
    names = fx.names
    base_cols = [n for n in names if not n.startswith(tuple(REF_FEATURES))]
    models = {"base": LinearModel.fit(Xf[:, [names.index(n) for n in base_cols]], y, base_cols)}
    if use_empty:
        models["with_empty"] = LinearModel.fit(Xf, y, names)
    thr = {"edges": best_threshold(Xf[:, names.index(f"edge_density@{fx.heights[0]:g}m")], y),
           "mog2": best_threshold(M, y)}
    meta = {"trained_on": [str(v) for v, *_ in srcs], "samples": int(len(y)), "heights": list(fx.heights),
            "occupied_share": round(float(y.mean()), 3), "empty_bays_replaced": replaced}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_models(a.out, models, thr, meta)
    print(f"{len(srcs)} clip(s), {len(y)} bay-frames ({y.mean():.0%} occupied), sampled at heights {fx.heights} m")
    for k, m in models.items():
        acc = ((m.proba(Xf, names) > 0.5) == y).mean()
        print(f"  {k:10s} training accuracy {acc:.2%}  largest weights: " +
              ", ".join(f"{n} {c:+.2f}" for n, c in sorted(zip(m.features, m.coef), key=lambda t: -abs(t[1]))[:4]))
    print(f"  baselines: edge-density threshold {thr['edges']:.3f}, MOG2 foreground threshold {thr['mog2']:.3f}")
    if replaced:
        print(f"  empty-lot photos: bays {', '.join(replaced)} had a car in them; their reference was replaced")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
