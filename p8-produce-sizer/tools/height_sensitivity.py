#!/usr/bin/env python3
"""How wrong are the sizes if the assumed height/width ratio is wrong?

  python tools/height_sensitivity.py data/tomato_oblique --camera out/camera.json

The ellipsoid fit needs the fruit's height relative to its width (HRATIO in produce/measure.py:
tomatoes 0.83, dates 0.92). Real fruit vary (the generator draws tomatoes 0.74-0.92, dates
0.85-1.0). This re-measures the same photos with the ratio scaled by 0.8 ... 1.2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import match, truth_masks  # noqa: E402
from produce.geometry import Camera  # noqa: E402
from produce.measure import HRATIO  # noqa: E402
from produce.sizer import measure_photo  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--photos", type=int, default=15)
    a = ap.parse_args(argv)
    cam = Camera.load(a.camera)
    kind = "tomato" if "tomato" in a.folder.name else "date"
    print(f"{a.folder}: length MAE (mm) when the assumed height ratio is scaled by")
    for scale in (0.8, 0.9, 1.0, 1.1, 1.2):
        err = []
        for tp in sorted((a.folder / "truth").glob("*.json"))[:a.photos]:
            tr = json.loads(tp.read_text())
            img = cv2.imread(str(a.folder / "photos" / (tp.stem + ".jpg")))
            try:
                res = measure_photo(img, cam, kind, None, hratio=HRATIO[kind] * scale, reference=tr.get("reference", "card"),
                                    marker_mm=tr.get("marker_mm") or 40.0)
            except RuntimeError:
                continue
            ign = {i for i, it in enumerate(tr["items"]) if it.get("cut_by_frame")}
            for f, i, _ in match(res, truth_masks(tr, img.shape[:2]), ign)[0]:
                err.append(f.length_mm - tr["items"][i]["length_mm"])
        e = np.array(err)
        print(f"  x{scale:.1f} (ratio {HRATIO[kind] * scale:.2f}): MAE {np.abs(e).mean():.2f}, bias {e.mean():+.2f} ({len(e)} fruit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
