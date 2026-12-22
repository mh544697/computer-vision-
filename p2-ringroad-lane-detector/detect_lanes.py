#!/usr/bin/env python3
"""Run the lane detector on a dashcam video (or a single image).

  python detect_lanes.py clip.mp4                       # -> out/clip_lanes.mp4 + out/clip_log.csv
  python detect_lanes.py clip.mp4 --debug               # show ROI, Hough segments, edge inset
  python detect_lanes.py frame.jpg --debug              # single image -> out/frame_lanes.jpg
  python detect_lanes.py clip.mp4 --roi-top 0.6 --roi-bottom 0.88   # adapt the ROI to your camera
  python detect_lanes.py clip.mp4 --no-smoothing        # ablation: raw per-frame lines
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import cv2

from lanes import LaneConfig, LaneDetector, draw

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def build_config(a) -> LaneConfig:
    cfg = LaneConfig()
    if a.config:
        for k, v in json.loads(Path(a.config).read_text()).items():
            setattr(cfg, k, v)
    for f in fields(LaneConfig):
        v = getattr(a, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    if a.no_smoothing:
        cfg.smooth_alpha, cfg.smooth_beta, cfg.max_missing, cfg.max_jump_frac = 1.0, 0.0, 0, 10.0
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-smoothing", action="store_true")
    ap.add_argument("--config", help="JSON file with LaneConfig overrides")
    ap.add_argument("--max-frames", type=int, default=0)
    for f in fields(LaneConfig):  # every config value is also a CLI flag
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(f.default), default=None)
    a = ap.parse_args(argv)
    cfg = build_config(a)
    det = LaneDetector(cfg)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.input.suffix.lower() in IMG_EXT:
        img = cv2.imread(str(a.input))
        res = det.process(img)
        out = a.out / f"{a.input.stem}_lanes.jpg"
        cv2.imwrite(str(out), draw(img, res, cfg, debug=a.debug))
        print(f"offset={res.offset_m} departure={res.departure} -> {out}")
        return 0

    cap = cv2.VideoCapture(str(a.input))
    if not cap.isOpened():
        print(f"cannot open {a.input}")
        return 1
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = a.out / f"{a.input.stem}_lanes.mp4"
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    log_path = a.out / f"{a.input.stem}_log.csv"
    n, t0, warn_frames = 0, time.perf_counter(), 0
    with open(log_path, "w", newline="") as fcsv:
        lw = csv.writer(fcsv)
        lw.writerow(["frame", "time_s", "left_m", "left_b", "right_m", "right_b", "offset_m", "departure",
                     "n_left_segments", "n_right_segments", "left_measured", "right_measured"])
        while True:
            ok, frame = cap.read()
            if not ok or (a.max_frames and n >= a.max_frames):
                break
            res = det.process(frame)
            fps = (n + 1) / (time.perf_counter() - t0)
            wr.write(draw(frame, res, cfg, debug=a.debug, fps=fps))
            L, R = res.left, res.right
            lw.writerow([n, round(n / fps_in, 3),
                         *(round(v, 4) if v is not None else "" for v in (L and L.m, L and L.b, R and R.m, R and R.b)),
                         "" if res.offset_m is None else round(res.offset_m, 3), res.departure,
                         len(res.segments["left"]), len(res.segments["right"]),
                         int(res.raw_left is not None), int(res.raw_right is not None)])
            warn_frames += res.departure in ("left", "right")
            n += 1
    wr.release()
    dt = time.perf_counter() - t0
    print(f"{n} frames in {dt:.1f}s ({n / dt:.0f} fps incl. drawing/encoding); "
          f"departure warning on {warn_frames} frames\n-> {out_path}\n-> {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
