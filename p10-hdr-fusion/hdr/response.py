"""Linearise: the camera response curve, assumed or recovered.

A pixel value Z is f(E * t): scene radiance E times exposure time t, through the camera's
non-linear response f. Merging needs g = ln f^-1, i.e. ln(E t) for every Z.

  assumed:   Z/255 = x^(1/gamma)  ->  g(Z) = gamma * ln(Z/255)      ("undo the gamma")
  parametric (default): g(Z) = gamma * ln(u) + sum_k a_k (u^k - 1), u = Z/255. Fitted from pairs
             of shots: the same pixel in shots j and k must satisfy g(Z_j) - g(Z_k) = ln(t_j / t_k),
             which is linear in (gamma, a_k); thousands of well-exposed pixel pairs, robust
             re-weighting against misaligned or moving pixels. Few unknowns: stable with 3 shots.
  debevec:   Debevec & Malik 1997, non-parametric. For pixels i seen in exposures j:
             g(Z_ij) = ln E_i + ln t_j, with g smooth (lambda * g'' = 0) and g(128) = 0,
             weighted by a hat function (trust mid-tones). One linear least-squares problem
             per colour channel, unknowns: g(0..255) and ln E_i for the sampled pixels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

Z = np.arange(256)


def hat(z):
    """Mid-tone weight: 0 at black and at white, 1 in the middle."""
    z = np.asarray(z, np.float64)
    return np.minimum(z, 255 - z) / 127.5


def gamma_response(gamma=2.2):
    g = gamma * np.log(np.maximum(Z, 0.5) / 255.0)
    return np.stack([g, g, g])


def sample_pixels(images, n=400, rng=None):
    """Pixel positions spread over the frame and over the brightness range of the middle shot."""
    rng = rng or np.random.default_rng(0)
    mid = images[len(images) // 2]
    g = mid.mean(2) if mid.ndim == 3 else mid
    h, w = g.shape
    # smooth spots only: an edge moves the value between exposures under any small misalignment
    gy, gx = np.gradient(g.astype(np.float32))
    flat = np.hypot(gx, gy) < 4
    ys, xs = np.nonzero(flat[4:-4, 4:-4])
    ys, xs = ys + 4, xs + 4
    vals = g[ys, xs]
    picks = []
    for lo in range(0, 256, 16):             # stratify by brightness
        idx = np.flatnonzero((vals >= lo) & (vals < lo + 16))
        if len(idx):
            picks.extend(rng.choice(idx, min(len(idx), max(1, n // 16)), replace=False))
    picks = np.array(picks)
    return ys[picks], xs[picks]


def debevec(images, times, lam=60.0, n=400, rng=None):
    """Recover g (3, 256) from a bracket (list of uint8 BGR) with exposure times."""
    ys, xs = sample_pixels(images, n, rng)
    P, N = len(images), len(ys)
    lt = np.log(np.asarray(times, np.float64))
    out = []
    for c in range(3):
        Zs = np.stack([im[ys, xs, c] for im in images], axis=1).astype(int)    # (N, P)
        rows = N * P + 1 + 254
        A = np.zeros((rows, 256 + N))
        b = np.zeros(rows)
        k = 0
        for i in range(N):
            for j in range(P):
                wij = hat(Zs[i, j]) + 1e-3
                A[k, Zs[i, j]] = wij
                A[k, 256 + i] = -wij
                b[k] = wij * lt[j]
                k += 1
        A[k, 128] = 1.0                       # fixes the unknown scale: g(128) = 0
        k += 1
        for z in range(1, 255):
            wz = hat(z) + 1e-3
            A[k, z - 1], A[k, z], A[k, z + 1] = lam * wz, -2 * lam * wz, lam * wz
            k += 1
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        g = x[:256]
        out.append(np.maximum.accumulate(g))  # a response curve is monotone
    return np.stack(out)


def parametric(images, times, degree=3, n=6000, rng=None, valid=(8, 247)):
    """Fit g(Z) = gamma ln u + sum a_k (u^k - 1) per channel from pixel pairs (see module doc)."""
    rng = rng or np.random.default_rng(0)
    h, w = images[0].shape[:2]
    lt = np.log(np.asarray(times, np.float64))
    u = np.maximum(Z, 0.5) / 255.0
    basis = np.stack([np.log(u)] + [u ** k - 1 for k in range(1, degree + 1)], axis=1)   # (256, 1 + degree)
    # flat pixels only (edges move under any residual misalignment)
    g0 = images[len(images) // 2].mean(2).astype(np.float32)
    gy, gx = np.gradient(cv2_blur(g0))
    flat = np.hypot(gx, gy) < 3
    ys, xs = np.nonzero(flat)
    pick = rng.choice(len(ys), min(n, len(ys)), replace=False)
    ys, xs = ys[pick], xs[pick]
    out = []
    for c in range(3):
        rows, rhs = [], []
        for j in range(len(images)):
            for k in range(j + 1, len(images)):
                zj, zk = images[j][ys, xs, c].astype(int), images[k][ys, xs, c].astype(int)
                ok = (zj > valid[0]) & (zj < valid[1]) & (zk > valid[0]) & (zk < valid[1])
                rows.append(basis[zj[ok]] - basis[zk[ok]])
                rhs.append(np.full(ok.sum(), lt[j] - lt[k]))
        A, b = np.concatenate(rows), np.concatenate(rhs)
        wt = np.ones(len(b))
        for _ in range(6):                    # iteratively re-weighted least squares (Huber-like)
            x, *_ = np.linalg.lstsq(A * wt[:, None], b * wt, rcond=None)
            r = A @ x - b
            sc = 1.4826 * np.median(np.abs(r)) + 1e-6
            wt = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * sc))
        g = basis @ x
        # outside the fitted range ln(u) can run away (Z -> 0): continue the curve linearly
        lo, hi = valid[0] + 1, valid[1] - 1
        g[:lo] = g[lo] - (lo - Z[:lo]) * (g[lo + 4] - g[lo]) / 4
        g[hi + 1:] = g[hi] + (Z[hi + 1:] - hi) * (g[hi] - g[hi - 4]) / 4
        out.append(np.maximum.accumulate(g - g[128]))
    return np.stack(out)


def cv2_blur(a):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), 1.0)


def consistency(images, g, times, valid=(10, 245), n=40000, rng=None):
    """How well a response curve explains the bracket, without ground truth: for pixels seen
    well in two adjacent shots, the median |difference| of their ln radiance (0 = perfect)."""
    rng = rng or np.random.default_rng(1)
    h, w = images[0].shape[:2]
    idx = rng.choice(h * w, min(n, h * w), replace=False)
    errs = []
    for j in range(len(images) - 1):
        a = images[j].reshape(-1, 3)[idx].astype(int)
        b = images[j + 1].reshape(-1, 3)[idx].astype(int)
        for c in range(3):
            ok = (a[:, c] > valid[0]) & (a[:, c] < valid[1]) & (b[:, c] > valid[0]) & (b[:, c] < valid[1])
            d = (g[c][a[ok, c]] - np.log(times[j])) - (g[c][b[ok, c]] - np.log(times[j + 1]))
            errs.append(np.abs(d))
    e = np.concatenate(errs) if errs else np.array([np.inf])
    return float(np.median(e))


def auto(images, times):
    """Pick the response curve that best explains this bracket (lowest consistency error):
    the parametric fit (cubic or linear correction) or Debevec-Malik. Returns (g, name, scores)."""
    cands = {"parametric": parametric(images, times), "parametric-linear": parametric(images, times, degree=1),
             "debevec": debevec(images, times)}
    scores = {k: consistency(images, g, times) for k, g in cands.items()}
    best = min(scores, key=scores.get)
    return cands[best], best, scores


def save(path, g, meta=None):
    Path(path).write_text(json.dumps({"g": np.round(g, 5).tolist(), **(meta or {})}))


def load(path):
    return np.array(json.loads(Path(path).read_text())["g"], np.float64)
