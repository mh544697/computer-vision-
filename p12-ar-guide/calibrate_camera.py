#!/usr/bin/env python3
"""One-time setup: camera intrinsics and lens distortion from chessboard photos.

  python calibrate_camera.py data/calib --cols 9 --rows 6 --square 0.025 -o out/camera.json

Print a chessboard (9 x 6 inner corners here), photograph it 10-20 times with the
phone or webcam the guide will run on: different distances, tilts, and corners of the frame.
Prints the RMS reprojection error and the per-photo error (re-take any photo far above
the rest), and writes K and the distortion coefficients.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from ar.camera import Camera

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def find_corners(gray, size):
    ok, c = cv2.findChessboardCorners(gray, size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (7, 7), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-3))


def calibrate(paths, cols, rows, square, k3=False):
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    objs, imgs, used, size = [], [], [], None
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            print(f"  {p.name}: unreadable, skipped")
            continue
        if size is None:
            size = im.shape[::-1]
        elif im.shape[::-1] != size:
            print(f"  {p.name}: different size {im.shape[::-1]} (all photos must come from the same camera mode), skipped")
            continue
        c = find_corners(im, (cols, rows))
        if c is None:
            print(f"  {p.name}: board not found, skipped")
            continue
        objs.append(obj)
        imgs.append(c)
        used.append(p.name)
    if len(objs) < 6:
        raise SystemExit(f"only {len(objs)} usable photos: need at least 6 (10-20 recommended)")
    # k3 (r^6) is left at 0 unless asked for: with an ordinary lens it mostly fits noise and
    # then extrapolates badly towards the frame edges, where markers often are when you pan
    flags = 0 if k3 else cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags)
    per = []
    for o, i, r, t in zip(objs, imgs, rvecs, tvecs):
        pr, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
    allc = np.concatenate([i.reshape(-1, 2) for i in imgs])
    cover = np.zeros((8, 8), bool)
    cover[np.clip((allc[:, 1] / size[1] * 8).astype(int), 0, 7), np.clip((allc[:, 0] / size[0] * 8).astype(int), 0, 7)] = True
    return Camera(K, dist.ravel()[:5], size=size), rms, dict(zip(used, per)), float(cover.mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres (does not change K or the distortion; only the board poses)")
    ap.add_argument("--k3", action="store_true", help="also fit k3 (wide-angle / fisheye-ish lenses)")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/camera.json"))
    a = ap.parse_args(argv)
    paths = sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    cam, rms, per, cover = calibrate(paths, a.cols, a.rows, a.square, a.k3)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cam.save(a.out)
    print(f"{len(per)} photos used, RMS reprojection error {rms:.3f} px, corners cover {cover:.0%} of the frame")
    if cover < 0.6:
        print("  WARNING: the board never reached large parts of the frame; the distortion there is guessed. "
              "Add photos with the board in the corners and along the edges.")
    worst = sorted(per.items(), key=lambda kv: -kv[1])[:3]
    print("  worst photos: " + ", ".join(f"{k} {v:.2f} px" for k, v in worst))
    print(f"  fx {cam.K[0, 0]:.1f}  fy {cam.K[1, 1]:.1f}  cx {cam.K[0, 2]:.1f}  cy {cam.K[1, 2]:.1f}")
    print(f"  distortion k1 {cam.dist[0]:+.4f}  k2 {cam.dist[1]:+.4f}  p1 {cam.dist[2]:+.5f}  p2 {cam.dist[3]:+.5f}  k3 {cam.dist[4]:+.4f}")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
