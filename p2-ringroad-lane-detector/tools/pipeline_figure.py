#!/usr/bin/env python3
"""6-panel figure of every pipeline stage on one video frame (for reports / README).

  python tools/pipeline_figure.py clip.mp4 --frame 150 -o docs/pipeline.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lanes import LaneDetector, draw, roi_polygon  # noqa: E402


def panel(img, title, w=480):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((36, w, 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, img]), 0, 8, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frame", type=int, default=150)
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/pipeline.jpg"))
    a = ap.parse_args(argv)
    cap = cv2.VideoCapture(str(a.video))
    det = LaneDetector()
    for _ in range(a.frame + 1):  # run the tracker up to the frame so smoothing is warmed up
        ok, frame = cap.read()
        if not ok:
            break
        res = det.process(frame)
    c = det.cfg
    h, w = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (c.blur_ksize, c.blur_ksize), 0)
    k = max(3, int(c.tophat_width_frac * w))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    roi = frame.copy()
    cv2.polylines(roi, [roi_polygon(c, w, h)], True, (255, 200, 0), 3, cv2.LINE_AA)
    segs = frame.copy()
    for s, col in ((res.segments["left"], (255, 80, 80)), (res.segments["right"], (80, 80, 255))):
        for x1, y1, x2, y2 in np.asarray(s).reshape(-1, 4).astype(int):
            cv2.line(segs, (x1, y1), (x2, y2), col, 3, cv2.LINE_AA)
    if det.vp is not None:
        cv2.drawMarker(segs, tuple(int(v) for v in det.vp), (0, 255, 255), cv2.MARKER_CROSS, 30, 3)
    panels = [panel(gray, "1. grey + Gaussian blur"), panel(th, "2. white top-hat (thin bright)"),
              panel(roi, "3. trapezoidal ROI"), panel(cv2.dilate(res.edges, np.ones((2, 2), np.uint8)), "4. Canny inside ROI"),
              panel(segs, "5. HoughLinesP, ego pair, VP"), panel(draw(frame, res, c), "6. tracked lanes + offset")]
    grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
