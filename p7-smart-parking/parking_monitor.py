#!/usr/bin/env python3
"""Report which bays are occupied, frame by frame, from one fixed camera.

  python parking_monitor.py data/day2/day.mp4 --lot out/lot.json --model models/occupancy.json \\
                            --empty data/day2/empty.jpg -o out/day2

Outputs in -o:
  annotated.mp4       every bay green (free) / red (occupied), time and free count on top
  occupancy.csv       one row per frame: time, occupied, free, rate, then 0/1 per bay
  occupancy.png       occupancy rate over the day + a timeline per bay
  summary.json        peak and its time, mean rate, hours / visits / mean stay per bay
Timing comes from the clip's sidecar JSON (day.json next to day.mp4) or --start/--interval.
--method picks the classifier: learned (default), edges or mog2 (the baselines).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from parking.lot import Lot
from parking.occupancy import Hysteresis, Mog2Bays
from parking.pipeline import (FeatureExtractor, chart, draw, frames, heights_from_names, hhmm, load_models, summarise,
                              timing, write_log)


def run(source, lot, models, thresholds, method="learned", empty=None, reference=None, stabilize=True,
        smooth=True, start=0.0, interval=1.0, video_out=None, fps=12.0, progress=False):
    """Returns (times, states (n_frames x n_bays bool), probabilities)."""
    first = next(frames(source), None)
    if first is None:
        raise RuntimeError(f"no frames in {source}")
    model = models["with_empty" if (empty is not None and "with_empty" in models) else "base"]
    if reference is None:
        reference = lot.reference_image()
        if reference is None:
            print("  note: the lot file has no reference frame; aligning to this clip's first frame")
            reference = first
    fx = FeatureExtractor(lot, reference, empty if model is not models["base"] else None,
                          stabilize, judge=models.get("base"), heights=heights_from_names(model.features))
    mog = Mog2Bays(lot) if method == "mog2" else None
    hyst = None                      # created on the first frame, starting from its prediction
    vw = None
    times, states, probs = [], [], []
    t0 = time.time()
    for i, f in enumerate(frames(source)):
        X, shift, _ = fx(f)
        if method == "learned":
            p = model.proba(X, fx.names)
        elif method == "edges":
            p = 1 / (1 + np.exp(-(X[:, fx.names.index(f"edge_density@{fx.heights[0]:g}m")] - thresholds["edges"]) / 0.01))
        else:
            p = 1 / (1 + np.exp(-(mog.scores(f, shift) - thresholds["mog2"]) / 0.02))
        if smooth and hyst is None:
            hyst = Hysteresis(len(lot.bays), start=p)
        s = hyst.update(p) if smooth else p > 0.5
        t = start + i * interval / 3600
        times.append(t)
        states.append(s)
        probs.append(p)
        if video_out is not None:
            if vw is None:
                vw = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
            vw.write(draw(f, lot, s, shift, hhmm(t)))
        if progress and i % 100 == 0 and i:
            print(f"  frame {i}  {hhmm(t)}  {(i + 1) / (time.time() - t0):.1f} fps", flush=True)
    if vw is not None:
        vw.release()
    return np.array(times), np.array(states, bool), np.array(probs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="video file or folder of frames")
    ap.add_argument("--lot", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path("models/occupancy.json"))
    ap.add_argument("--method", choices=["learned", "edges", "mog2"], default="learned")
    ap.add_argument("--empty", type=Path, help="photo of the empty lot (improves the learned classifier)")
    ap.add_argument("--reference", type=Path, help="the frame the bays were defined on (default: the one saved with the lot)")
    ap.add_argument("--start", type=float, help="hour of the first frame (default: from the sidecar JSON)")
    ap.add_argument("--interval", type=float, help="seconds between frames (default: from the sidecar JSON)")
    ap.add_argument("--no-stabilize", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--truth", type=Path, help="ground truth (day.json): drawn on the chart and scored")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/monitor"))
    a = ap.parse_args(argv)
    lot = Lot.load(a.lot)
    models, thr, _ = load_models(a.model)
    empty = cv2.imread(str(a.empty)) if a.empty else None
    if a.empty and empty is None:
        raise SystemExit(f"cannot read {a.empty}")
    ref = cv2.imread(str(a.reference)) if a.reference else None
    start, interval = timing(a.source, a.start, a.interval)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    times, S, _ = run(a.source, lot, models, thr, a.method, empty, ref, not a.no_stabilize, not a.no_smooth,
                      start, interval, None if a.no_video else a.out / "annotated.mp4", progress=True)
    ids = [b.id for b in lot.bays]
    write_log(a.out / "occupancy.csv", times, ids, S)
    summ = summarise(times, ids, S, interval)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    Y = None
    if a.truth:
        Y = np.array([[int(c) for c in r] for r in json.loads(a.truth.read_text())["occupied"]], bool)[:len(S)]
        summ["accuracy_vs_truth"] = round(float((Y == S).mean()), 4)
        (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
        print(f"  vs truth: {100 * summ['accuracy_vs_truth']:.2f}% of bay-frames right")
    chart(a.out / "occupancy.png", times, ids, S, truth=Y, title=f"Occupancy {summ['from']}-{summ['to']}")
    print(f"{len(S)} frames in {time.time() - t0:.1f} s; peak {summ['peak_occupied']}/{len(ids)} at "
          f"{summ['peak_time']}, mean occupancy {summ['mean_rate']:.0%}")
    print(f"-> {a.out}/ (annotated.mp4, occupancy.csv, occupancy.png, summary.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
