"""Keypoints, descriptors and ratio-test matching (SIFT or ORB)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    pts: np.ndarray        # (N, 2) keypoint positions in full-resolution pixels
    desc: np.ndarray       # descriptors
    method: str
    size: tuple            # (w, h) of the image they came from


def detect(img, method="sift", max_side=1400, n_features=5000, cylinder_f=None) -> Features:
    """Detect on a downscaled grey copy (faster, and phone photos are noisy at 1:1).

    With `cylinder_f` (a rough focal length in pixels) the copy is first warped
    onto a cylinder. Two shots 40 degrees apart see their shared region stretched
    differently (1/cos^2 toward the edges); on the cylinder that region looks
    almost the same in both, so descriptors match far more often. Keypoints are
    mapped back to the original photo's coordinates.
    """
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if s < 1:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    mask, back = None, None
    if cylinder_f:
        from .geometry import from_cylinder
        hs, ws = gray.shape
        fs, c = cylinder_f * s, (ws / 2, hs / 2)
        xs, ys = np.meshgrid(np.arange(ws, dtype=np.float64), np.arange(hs, dtype=np.float64))
        mx, my, valid = from_cylinder(xs, ys, fs, c)
        inside = valid & (mx >= 0) & (mx <= ws - 1) & (my >= 0) & (my <= hs - 1)
        gray = cv2.remap(gray, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
        mask = cv2.erode(inside.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))

        def back(p):
            x, y, _ = from_cylinder(p[:, 0].astype(np.float64), p[:, 1].astype(np.float64), fs, c)
            return np.c_[x, y].astype(np.float32)
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=n_features)
    elif method == "orb":
        det = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    else:
        raise ValueError("method must be 'sift' or 'orb'")
    kps, desc = det.detectAndCompute(gray, mask)
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
    if back is not None and len(pts):
        pts = back(pts)
    pts = pts / s
    if desc is None:
        desc = np.zeros((0, 128 if method == "sift" else 32), np.float32 if method == "sift" else np.uint8)
    return Features(pts, desc, method, (w, h))


def match(f1: Features, f2: Features, ratio=None, cross_check=True) -> np.ndarray:
    """Lowe's ratio test (best / second-best distance < ratio), optionally symmetric.

    Returns an (M, 2) array of index pairs (i in f1, j in f2).
    """
    if len(f1.desc) < 2 or len(f2.desc) < 2:
        return np.empty((0, 2), int)
    if f1.method == "sift":
        ratio = ratio or 0.75
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        d1, d2 = f1.desc.astype(np.float32), f2.desc.astype(np.float32)
    else:
        ratio = ratio or 0.8
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        d1, d2 = f1.desc, f2.desc

    def one_way(a, b):
        out = {}
        for m in matcher.knnMatch(a, b, k=2):
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                out[m[0].queryIdx] = m[0].trainIdx
        return out

    fw = one_way(d1, d2)
    if cross_check:
        bw = one_way(d2, d1)
        pairs = [(i, j) for i, j in fw.items() if bw.get(j) == i]
    else:
        pairs = list(fw.items())
    return np.array(pairs, int).reshape(-1, 2)
