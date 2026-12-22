"""Load an exposure bracket and its exposure times.

Exposure times, in order of preference:
  --times 0.004 0.016 0.064          seconds, one per photo, on the command line
  <folder>/list.txt                  OpenCV's HDR sample format: "name value" with value = 1/t
  <scene>.json                       sidecar written by tools/make_scene.py ("exposure_times")
  EXIF ExposureTime                  what a camera writes into its JPEGs
Photos are returned shortest exposure first.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def exif_time(path):
    try:
        from PIL import Image
        ex = Image.open(path).getexif()
        v = ex.get_ifd(0x8769).get(33434) or ex.get(33434)      # ExposureTime
        return float(v) if v else None
    except Exception:
        return None


def load_bracket(paths, times=None):
    paths = [Path(p) for p in paths]
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0]
        lst = folder / "list.txt"
        if lst.exists() and times is None:
            names, vals = zip(*[ln.split()[:2] for ln in lst.read_text().splitlines() if ln.strip()])
            paths = [folder / n for n in names]
            times = [1.0 / float(v) for v in vals]
        else:
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if times is None and paths:
        stem = paths[0].stem.rsplit("_", 1)[0]
        side = paths[0].with_name(stem + ".json")
        if side.exists():
            times = json.loads(side.read_text())["exposure_times"]
    if times is None:
        times = [exif_time(p) for p in paths]
        if any(t is None for t in times):
            raise SystemExit("no exposure times: give --times, a list.txt, or photos with EXIF ExposureTime")
    if len(times) != len(paths):
        raise SystemExit(f"{len(paths)} photos but {len(times)} exposure times")
    if len(paths) < 2:
        raise SystemExit("need at least 2 exposures")
    images = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise SystemExit(f"cannot read {p}")
        images.append(im)
    shapes = {im.shape for im in images}
    if len(shapes) > 1:
        raise SystemExit(f"photos differ in size: {sorted(shapes)}")
    order = np.argsort(times)
    return [images[k] for k in order], [float(times[k]) for k in order], [paths[k] for k in order]


def save_hdr(path, rad):
    """Radiance .hdr (RGBE) - opens in Photoshop, GIMP, Luminance HDR, Blender."""
    cv2.imwrite(str(path), (rad / max(float(np.percentile(rad, 50)), 1e-12) * 0.18).astype(np.float32))
