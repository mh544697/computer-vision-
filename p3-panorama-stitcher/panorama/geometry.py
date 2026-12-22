"""Transform estimation written out by hand: DLT homography, affine fit, RANSAC,
plus the cylindrical projection used for wide panoramas."""
from __future__ import annotations

import numpy as np


def _normalise(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (pts - c) * s, T


def fit_homography(src, dst):
    """Normalised DLT: dst ~ H src, least squares over >= 4 pairs."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    s, Ts = _normalise(src)
    d, Td = _normalise(dst)
    n = len(s)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2], A[0::2, 2] = -s, -1
    A[0::2, 6:8], A[0::2, 8] = d[:, :1] * s, d[:, 0]
    A[1::2, 3:5], A[1::2, 5] = -s, -1
    A[1::2, 6:8], A[1::2, 8] = d[:, 1:] * s, d[:, 1]
    _, _, Vt = np.linalg.svd(A)
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def fit_affine(src, dst):
    """6-dof affine by least squares (>= 3 pairs), returned as a 3x3 matrix."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    A = np.c_[src, np.ones(len(src))]
    X, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return np.vstack([X.T, [0, 0, 1]])


MODELS = {"homography": (fit_homography, 4), "affine": (fit_affine, 3)}


def apply(H, pts):
    pts = np.asarray(pts, float)
    ph = pts @ H[:, :2].T + H[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):  # points at infinity -> inf, filtered by callers
        return ph[:, :2] / ph[:, 2:3]


def ransac(src, dst, model="homography", thresh=3.0, conf=0.999, max_iters=3000, rng=None):
    """Robustly fit `model` mapping src -> dst. Returns (M, inlier_mask) or (None, None).

    The number of iterations adapts to the best inlier ratio seen so far:
    N = log(1 - conf) / log(1 - w^k), with k the minimal sample size.
    """
    fit, k = MODELS[model]
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < k + 2:
        return None, None
    rng = rng or np.random.default_rng(0)
    best_inl, best_cnt, iters, i = None, 0, max_iters, 0
    while i < iters:
        i += 1
        idx = rng.choice(n, k, replace=False)
        if k == 4:  # skip samples with three collinear points (degenerate homography)
            p = src[idx]
            tri = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
            def area2(a, b, c):
                u, v = p[b] - p[a], p[c] - p[a]
                return abs(u[0] * v[1] - u[1] * v[0])
            if any(area2(a, b, c) < 1.0 for a, b, c in tri):
                continue
        try:
            M = fit(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm(apply(M, src) - dst, axis=1)
        inl = err < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
            w = cnt / n
            iters = min(max_iters, int(np.ceil(np.log(1 - conf) / np.log(max(1e-12, 1 - w ** k)))) + 1)
    if best_inl is None or best_cnt < k + 2:
        return None, None
    for _ in range(2):  # refit on all inliers, recompute the inlier set
        M = fit(src[best_inl], dst[best_inl])
        best_inl = np.linalg.norm(apply(M, src) - dst, axis=1) < thresh
    return M, best_inl


# ---- cylindrical projection -------------------------------------------------
def to_cylinder(pts, f, centre):
    """Image points -> cylinder coordinates (same pixel scale at the centre)."""
    x = pts[:, 0] - centre[0]
    y = pts[:, 1] - centre[1]
    return np.c_[f * np.arctan2(x, f) + centre[0], f * y / np.hypot(x, f) + centre[1]]


def from_cylinder(xc, yc, f, centre):
    """Cylinder coordinates -> image coordinates (vectorised; used to build remap tables)."""
    th = (xc - centre[0]) / f
    x = f * np.tan(th)
    y = (yc - centre[1]) * np.hypot(x, f) / f
    valid = np.abs(th) < np.pi / 2 - 1e-3
    return x + centre[0], y + centre[1], valid


def focal_from_homography(H):
    """Focal length implied by a rotation-only homography (Szeliski & Shum 1997).

    H must map *centred* coordinates (origin at the principal point). Same
    case analysis as OpenCV's detail::focalsFromHomography. Returns None when
    this homography does not constrain f.
    """
    h = (H / H[2, 2]).ravel()

    def pick(d1, d2, v1, v2):
        if v1 < v2:
            v1, v2 = v2, v1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        return np.sqrt(v1) if v1 > 0 else None

    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
        f1 = pick(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1,
                  (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2)
        d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
        f0 = pick(d1, d2, -h[2] * h[5] / d1, (h[5] ** 2 - h[2] ** 2) / d2)
    if f0 is None or f1 is None or not np.isfinite(f0 * f1):
        return None
    return float(np.sqrt(f0 * f1))
