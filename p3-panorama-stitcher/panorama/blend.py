"""Exposure (gain) compensation, feather blending and multi-band (Laplacian
pyramid) blending for any number of warped images."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Warped:
    x0: int                 # top-left corner of this image's box in the canvas
    y0: int
    img: np.ndarray         # uint8 BGR, box-sized
    mask: np.ndarray        # uint8 0/255, valid pixels

    @property
    def box(self):
        h, w = self.mask.shape
        return self.x0, self.y0, self.x0 + w, self.y0 + h


def _overlap(a: Warped, b: Warped):
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    sa = (slice(y0 - ay0, y1 - ay0), slice(x0 - ax0, x1 - ax0))
    sb = (slice(y0 - by0, y1 - by0), slice(x0 - bx0, x1 - bx0))
    m = (a.mask[sa] > 0) & (b.mask[sb] > 0)
    return (sa, sb, m) if m.sum() > 100 else None


def gain_compensation(ws: list[Warped], sigma_n=10.0, sigma_g=0.1):
    """Brown & Lowe (2007) gains: minimise sum over overlaps of
    N_ij * ((g_i I_ij - g_j I_ji)^2 / sigma_n^2 + (1 - g_i)^2 / sigma_g^2)."""
    n = len(ws)
    A = np.zeros((n, n))
    b = np.zeros(n)
    gray = [cv2.cvtColor(w.img, cv2.COLOR_BGR2GRAY).astype(np.float64) for w in ws]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ov = _overlap(ws[i], ws[j])
            if ov is None:
                continue
            sa, sb, m = ov
            N = m.sum()
            Ii, Ij = gray[i][sa][m].mean(), gray[j][sb][m].mean()
            A[i, i] += N * (Ii * Ii / sigma_n ** 2 + 1 / sigma_g ** 2)
            A[i, j] -= N * Ii * Ij / sigma_n ** 2
            b[i] += N / sigma_g ** 2
    for i in range(n):
        if A[i, i] == 0:
            A[i, i], b[i] = 1, 1
    return np.linalg.solve(A, b)


def apply_gains(ws, gains):
    for w, g in zip(ws, gains):
        w.img = cv2.convertScaleAbs(w.img, alpha=float(g))


def _weight(w: Warped):
    """Feather weight: distance to the image border, so seams fade smoothly."""
    d = cv2.distanceTransform((w.mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    return d / (d.max() + 1e-6)


def blend_none(ws, size):
    W, H = size
    out = np.zeros((H, W, 3), np.uint8)
    for w in ws:
        x0, y0, x1, y1 = w.box
        m = w.mask > 0
        out[y0:y1, x0:x1][m] = w.img[m]
    return out


def blend_feather(ws, size):
    W, H = size
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for w in ws:
        x0, y0, x1, y1 = w.box
        wt = _weight(w)
        acc[y0:y1, x0:x1] += w.img.astype(np.float32) * wt[..., None]
        wsum[y0:y1, x0:x1] += wt
    return np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)


def seam_masks(ws, size):
    """Each canvas pixel goes to the image whose own centre it is closest to
    (largest feather weight): a simple, stable seam for multi-band blending."""
    W, H = size
    best = np.full((H, W), -1.0, np.float32)
    owner = np.full((H, W), -1, np.int16)
    for k, w in enumerate(ws):
        x0, y0, x1, y1 = w.box
        wt = _weight(w)
        sub = best[y0:y1, x0:x1]
        win = wt > sub
        sub[win] = wt[win]
        owner[y0:y1, x0:x1][win] = k
    return owner


def _fill_invalid(img, mask, sigma):
    """Extend an image beyond its valid region (normalised blur) so the pyramid
    does not pull black in from outside the photo."""
    m = (mask > 0).astype(np.float32)
    H, W = m.shape
    k = max(1, int(sigma // 4))  # wide blur done on a small copy: same result, far cheaper
    sw, sh = max(2, W // k), max(2, H // k)
    num = cv2.GaussianBlur(cv2.resize(img * m[..., None], (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), sigma / k)
    den = cv2.GaussianBlur(cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), sigma / k)
    fill = cv2.resize(num / np.maximum(den, 1e-4)[..., None], (W, H), interpolation=cv2.INTER_LINEAR)
    return np.where(m[..., None] > 0, img, fill)


def blend_multiband(ws, size, levels=None):
    """Burt & Adelson: blend each frequency band with a correspondingly blurred
    seam mask: low frequencies (exposure, sky) over a wide transition, fine
    detail over a narrow one, so seams vanish without ghosting."""
    W, H = size
    owner = seam_masks(ws, size)
    if levels is None:
        levels = int(np.clip(np.log2(min(W, H) / 16), 2, 7))
    pad_w, pad_h = (-W) % (2 ** levels), (-H) % (2 ** levels)
    Wp, Hp = W + pad_w, H + pad_h
    acc = None
    wacc = None
    for k, w in enumerate(ws):
        x0, y0, x1, y1 = w.box
        img = np.zeros((Hp, Wp, 3), np.float32)
        msk = np.zeros((Hp, Wp), np.uint8)
        img[y0:y1, x0:x1] = w.img
        msk[y0:y1, x0:x1] = w.mask
        img = _fill_invalid(img, msk, 2 ** levels)
        seam = (owner == k).astype(np.float32)
        seam = np.pad(seam, ((0, pad_h), (0, pad_w)))
        # Laplacian pyramid of the image, Gaussian pyramid of its seam mask
        g = [img]
        gm = [seam]
        for _ in range(levels):
            g.append(cv2.pyrDown(g[-1]))
            gm.append(cv2.pyrDown(gm[-1]))
        lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(levels)] + [g[-1]]
        if acc is None:
            acc = [np.zeros_like(l) for l in lap]
            wacc = [np.zeros_like(m) for m in gm]
        for i in range(levels + 1):
            acc[i] += lap[i] * gm[i][..., None]
            wacc[i] += gm[i]
    bands = [a / np.maximum(wm, 1e-6)[..., None] for a, wm in zip(acc, wacc)]
    out = bands[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(bands[i].shape[1], bands[i].shape[0])) + bands[i]
    out = out[:H, :W]
    valid = owner >= 0
    out[~valid] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


BLENDERS = {"none": blend_none, "feather": blend_feather, "multiband": blend_multiband}
