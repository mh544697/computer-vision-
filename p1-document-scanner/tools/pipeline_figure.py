#!/usr/bin/env python3
"""Draw a 5-panel figure of every pipeline stage for one photo (for reports / README).

  python tools/pipeline_figure.py photo.jpg -o docs/pipeline.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner import detect_document, draw_detection, enhance, warp_document  # noqa: E402
from scanner.detect import _auto_canny, _color_canny, _prep  # noqa: E402


def panel(img, title, h=460):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    bar = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, img]), 0, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/pipeline.jpg"))
    ap.add_argument("--aspect", default="auto")
    a = ap.parse_args(argv)
    img = cv2.imread(str(a.photo))
    small = cv2.resize(img, None, fx=1000 / max(img.shape[:2]), fy=1000 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = _auto_canny(_prep(gray)) | _color_canny(small, 60, 160)
    det = detect_document(img)
    page, _ = warp_document(img, det.corners, aspect=a.aspect)
    panels = [panel(img, "1. photo"), panel(edges, "2. Canny (text closed away)"),
              panel(draw_detection(img, det), "3. corners"), panel(page, "4. homography warp"),
              panel(enhance(page, "bw"), "5. adaptive threshold")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
