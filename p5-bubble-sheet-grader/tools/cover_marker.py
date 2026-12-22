#!/usr/bin/env python3
"""Copy a simulated class and cover one corner marker of every photo with a "thumb".

  python tools/cover_marker.py data/class1 data/class1_thumb --seed 77

The truth file is copied unchanged, so evaluate.py can score the covered photos.
Which corner is covered is random per photo; the thumb is a skin-coloured ellipse
about 1.5-2x the marker size, placed over the marker's centre.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omr.grader import find_markers  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--seed", type=int, default=77)
    a = ap.parse_args(argv)
    (a.dst / "photos").mkdir(parents=True, exist_ok=True)
    shutil.copy(a.src / "truth.json", a.dst / "truth.json")
    rng = np.random.default_rng(a.seed)
    n = 0
    for p in sorted((a.src / "photos").glob("*.jpg")):
        img = cv2.imread(str(p))
        pts, _ = find_markers(img)
        if pts is None:
            continue
        c = pts[int(rng.integers(0, 4))]
        unit = np.sqrt(cv2.contourArea(np.float32(pts))) / 14      # about one marker width
        axes = (int(unit * rng.uniform(1.6, 2.2)), int(unit * rng.uniform(2.6, 3.4)))
        colour = tuple(int(v) for v in rng.uniform([120, 150, 190], [150, 180, 225]))
        centre = (int(c[0] + rng.uniform(-5, 5)), int(c[1] + rng.uniform(-5, 5)))
        cv2.ellipse(img, centre, axes, float(rng.uniform(0, 180)), 0, 360, colour, -1, cv2.LINE_AA)
        cv2.imwrite(str(a.dst / "photos" / p.name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n += 1
    print(f"wrote {n} photos with one marker covered to {a.dst}/photos")


if __name__ == "__main__":
    main()
