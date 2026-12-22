#!/usr/bin/env python3
"""4-panel pipeline figure for one sheet photo.

  python tools/pipeline_figure.py photo.jpg --template samples/quiz1.json --key key.txt -o docs/pipeline.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade import annotate, load_key  # noqa: E402
from omr.grader import GradeConfig, find_markers, read_sheet, score  # noqa: E402
from omr.template import Template  # noqa: E402


def panel(img, title, h=640):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    bar = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, img]), 0, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/pipeline.jpg"))
    a = ap.parse_args(argv)
    t = Template.load(a.template)
    key = load_key(a.key, t)
    img = cv2.imread(str(a.photo))
    cfg = GradeConfig()
    m, _ = find_markers(img)
    vis = img.copy()
    for k, p in enumerate(m):
        cv2.circle(vis, tuple(p.astype(int)), 28, (0, 0, 255) if k == 0 else (0, 200, 0), 6)
        cv2.putText(vis, ["TL (hollow)", "TR", "BR", "BL"][k], tuple((p + [30, -30]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255) if k == 0 else (0, 160, 0), 4, cv2.LINE_AA)
    res = read_sheet(img, t, cfg)
    score(res, key)
    binv = cv2.adaptiveThreshold(cv2.GaussianBlur(res.rectified, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, int(4 * t.bubble_r * cfg.ppm) | 1, 12)
    binv &= (res.rectified < 170).astype(np.uint8) * 255
    pans = [panel(vis, "1. photo + corner markers"), panel(res.rectified, "2. homography + flattened light"),
            panel(255 - binv, "3. adaptive threshold (ink only)"), panel(annotate(res, t, key, cfg.ppm), "4. read + scored")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.hstack(pans), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
