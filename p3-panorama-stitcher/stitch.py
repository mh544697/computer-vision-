#!/usr/bin/env python3
"""Stitch N overlapping photos into one panorama, in any input order.

  python stitch.py --folder photos/ -o pano.jpg
  python stitch.py a.jpg b.jpg c.jpg -o pano.jpg --blend feather
  python stitch.py --folder photos/ --features orb --projection cylindrical --debug dbg/
  python stitch.py --folder photos/ --compare-blending compare.jpg     # none vs feather vs multi-band
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from panorama import Stitcher, draw_matches
from panorama.blend import BLENDERS

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def report(names, res):
    reg = res.registration
    n = len(names)
    print(f"\nImages ({n}):")
    for k, nm in enumerate(names):
        tag = " (reference)" if k == reg.reference else " (DISCARDED: no reliable overlap)" if k in reg.discarded else ""
        print(f"  [{k}] {nm:28s} {res.n_features[k]:5d} keypoints{tag}")
    print("\nInlier matches per pair (blank = not a reliable overlap):")
    print("      " + "".join(f"{k:>6d}" for k in range(n)))
    for i in range(n):
        row = ""
        for j in range(n):
            p = reg.pairs.get((min(i, j), max(i, j)))
            row += f"{'':>6s}" if i == j or p is None or not p.confident else f"{p.n_inliers:6d}"
        print(f"  {i:>3d} {row}")
    print(f"\nSpanning tree edges : {reg.tree_edges}")
    print(f"Detected order (L->R): {' -> '.join(names[k] for k in reg.order)}")
    print(f"Projection          : {reg.projection}" + (f" (focal estimate {reg.focal:.0f} px)" if reg.focal else ""))
    print(f"Alignment RMS       : {reg.rms_before:.2f} px after chaining -> {reg.rms_after:.2f} px after global refinement")
    if res.gains is not None:
        print(f"Exposure gains      : {np.round(res.gains, 3).tolist()} (in order {reg.order})")
    print(f"Canvas {res.canvas_size[0]}x{res.canvas_size[1]}" + (f", cropped to {res.panorama.shape[1]}x{res.panorama.shape[0]}" if res.crop_box else ""))
    print("Timings: " + ", ".join(f"{k} {v:.2f}s" for k, v in res.timings.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("panorama.jpg"))
    ap.add_argument("--features", choices=["sift", "orb"], default="sift")
    ap.add_argument("--blend", choices=list(BLENDERS), default="multiband")
    ap.add_argument("--projection", choices=["auto", "plane", "cylindrical"], default="auto")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--no-gain", action="store_true", help="skip exposure compensation")
    ap.add_argument("--no-refine", action="store_true", help="skip global least-squares refinement")
    ap.add_argument("--max-side", type=int, default=2000, help="work at this max image side (0 = full size)")
    ap.add_argument("--debug", type=Path, help="folder for match visualisations and the layout figure")
    ap.add_argument("--compare-blending", type=Path, help="write a none/feather/multiband comparison figure")
    a = ap.parse_args(argv)

    paths = list(a.images)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if len(paths) < 2:
        ap.error("need at least two images")
    imgs = [cv2.imread(str(p)) for p in paths]
    if any(i is None for i in imgs):
        ap.error("could not read: " + ", ".join(str(p) for p, i in zip(paths, imgs) if i is None))
    names = [p.name for p in paths]

    t0 = time.perf_counter()
    st = Stitcher(a.features, a.blend, a.projection, crop=not a.no_crop, gain=not a.no_gain,
                  refine=not a.no_refine, max_side=a.max_side)
    try:
        res = st.stitch(imgs)
    except RuntimeError as e:
        print(f"stitching failed: {e}")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), res.panorama, [cv2.IMWRITE_JPEG_QUALITY, 92])
    report(names, res)
    print(f"\nPanorama -> {a.out}  ({time.perf_counter() - t0:.1f}s total)")

    if a.debug:
        a.debug.mkdir(parents=True, exist_ok=True)
        reg = res.registration
        # draw with the keypoints the registration actually used: detecting again would give a
        # different list (the pipeline detects on a cylinder-warped copy), so the match indices
        # would point at the wrong points, or past the end of the list
        small, feats = res.work_images, res.features
        for i, j in reg.tree_edges:
            i, j = min(i, j), max(i, j)
            vis = draw_matches(small[i], small[j], feats[i], feats[j], reg.pairs[(i, j)])
            cv2.imwrite(str(a.debug / f"matches_{i}_{j}.jpg"), cv2.resize(vis, None, fx=0.5, fy=0.5))
        # layout: every photo's outline and its order number on the uncropped canvas
        W, H = res.canvas_size
        lay = np.zeros((H, W, 3), np.uint8)
        for wp, k in zip(res.warped, reg.order):
            x0, y0, x1, y1 = wp.box
            lay[y0:y1, x0:x1][wp.mask > 0] = wp.img[wp.mask > 0]
        for pos, (wp, k) in enumerate(zip(res.warped, reg.order)):
            cnts, _ = cv2.findContours(wp.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            col = tuple(int(c) for c in np.random.default_rng(k).integers(80, 255, 3))
            cv2.drawContours(lay, cnts, -1, col, 4, offset=(wp.x0, wp.y0))
            m = cv2.moments(wp.mask)
            cx, cy = int(m["m10"] / m["m00"]) + wp.x0, int(m["m01"] / m["m00"]) + wp.y0
            cv2.putText(lay, f"{pos + 1}: {names[k]}", (cx - 120, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(lay, f"{pos + 1}: {names[k]}", (cx - 120, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)
        cv2.imwrite(str(a.debug / "layout.jpg"), lay, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Debug figures -> {a.debug}/")

    if a.compare_blending:
        compare(res, a.compare_blending)
    return 0


def compare(res, out_path):
    """Crop around the seam with the largest exposure jump, under each blender (no gain fix)."""
    from panorama.blend import Warped
    W, H = res.canvas_size
    ws = [Warped(w.x0, w.y0, w.img, w.mask) for w in res.warped]
    if res.gains is not None:  # undo the gains so the comparison shows the raw exposure differences
        ws = [Warped(w.x0, w.y0, cv2.convertScaleAbs(w.img, alpha=1 / g), w.mask) for w, g in zip(ws, res.gains)]
    k = int(np.argmax(np.abs(np.diff(res.gains)))) if res.gains is not None else 0
    a, b = ws[k], ws[k + 1]
    xs = max(a.x0, b.x0), min(a.box[2], b.box[2])
    cx = (xs[0] + xs[1]) // 2
    cy = (max(a.y0, b.y0) + min(a.box[3], b.box[3])) // 2
    half_w, half_h = 450, 300
    x0, x1 = max(0, cx - half_w), min(W, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(H, cy + half_h)
    tiles = []
    for name in ("none", "feather", "multiband"):
        pano = BLENDERS[name](ws, (W, H))[y0:y1, x0:x1].copy()
        cv2.putText(pano, name, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(pano, name, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(pano)
    gained = [Warped(w.x0, w.y0, w.img, w.mask) for w in res.warped]
    pano = BLENDERS["multiband"](gained, (W, H))[y0:y1, x0:x1].copy()
    cv2.putText(pano, "multiband + gain", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(pano, "multiband + gain", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(pano)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Blending comparison -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
