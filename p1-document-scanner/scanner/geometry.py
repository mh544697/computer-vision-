"""Geometry helpers: corner ordering, homography (DLT), output sizing, warping.

The homography is computed with our own normalised Direct Linear Transform so
the maths is visible and testable; `cv2.getPerspectiveTransform` is only used in
the tests as a reference.
"""
from __future__ import annotations

import numpy as np
import cv2

# Physical aspect ratios (long side / short side) of common documents.
ASPECTS = {
    "a4": 297.0 / 210.0,
    "letter": 11.0 / 8.5,
    "id1": 85.60 / 53.98,  # ISO/IEC 7810 ID-1: national ID cards, bank cards
    "a5": 210.0 / 148.0,
}


def order_corners(pts) -> np.ndarray:
    """Return the 4 points ordered TL, TR, BR, BL (image coordinates, y down).

    Sorting by angle around the centroid works for any rotation, unlike the
    common x+y / x-y trick which breaks near 45 degrees.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise on screen (y axis points down)
    start = int(np.argmin(pts.sum(axis=1)))  # top-left = smallest x + y
    return np.roll(pts, -start, axis=0).astype(np.float32)


def _normalise(pts: np.ndarray):
    """Hartley normalisation: centroid to origin, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def homography_dlt(src, dst) -> np.ndarray:
    """3x3 homography H with dst ~ H @ src, from >= 4 correspondences (DLT + SVD)."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need >= 4 matching point pairs")
    s, Ts = _normalise(src)
    d, Td = _normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def output_size(corners, aspect: str | float | None = None, max_side: int | None = None):
    """Width/height of the rectified page.

    Without an aspect we use the longest measured edges (classic CamScanner
    approach). Perspective shortens the far edge, so for known paper sizes it is
    better to fix the aspect ratio and keep the orientation we measured.
    """
    tl, tr, br, bl = np.asarray(corners, dtype=np.float64)
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if aspect not in (None, "auto"):
        r = ASPECTS[aspect] if isinstance(aspect, str) else float(aspect)
        long_side = max(w, h)
        if h >= w:  # portrait
            w, h = long_side / r, long_side
        else:  # landscape
            w, h = long_side, long_side / r
    if max_side and max(w, h) > max_side:
        k = max_side / max(w, h)
        w, h = w * k, h * k
    return int(round(w)), int(round(h))


def warp_document(img, corners, aspect=None, max_side=None):
    """Rectify the quadrilateral `corners` (TL, TR, BR, BL) to a flat page."""
    corners = order_corners(corners)
    w, h = output_size(corners, aspect, max_side)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    H = homography_dlt(corners, dst)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return out, H


def quad_is_plausible(quad, img_shape, min_area_frac=0.08) -> bool:
    """Reject degenerate quads: too small, non-convex, or with extreme angles."""
    q = order_corners(quad)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(q)
    if area < min_area_frac * img_shape[0] * img_shape[1]:
        return False
    if hugs_frame(q, img_shape):
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if not 40 <= ang <= 140:
            return False
    return True


def hugs_frame(quad, img_shape, tol=4) -> bool:
    """True if any side of the quad runs along the image border.

    That is almost always the photo's own frame (or a page cut off by it),
    not a page outline we can trust.
    """
    h, w = img_shape[:2]
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        for axis, lim in ((0, 0), (0, w - 1), (1, 0), (1, h - 1)):
            if abs(a[axis] - lim) <= tol and abs(b[axis] - lim) <= tol:
                return True
    return False
