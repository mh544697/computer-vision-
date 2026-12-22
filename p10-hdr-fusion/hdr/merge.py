"""Merge a linearised bracket into one radiance map, optionally removing ghosts.

ln E = sum_j w_j (g(Z_j) - ln t_j) / sum_j w_j       (per pixel and channel)

weights:
  hat     w(Z): trust mid-tones, distrust near-black (noise) and near-white (clipping)
  snr     w(Z) * t_j: of two shots that both see a pixel well, the longer one has collected
          more light, hence less relative noise
Where every shot is clipped (the sun) the shortest exposure is used as a lower bound; where
every shot is black, the longest.

Ghosts. If something moves between the shots, each shot sees it somewhere else and the
merge shows it several times, half transparent. Reference-based deghosting: pick the middle
shot as the truth for *what* is where; any other shot's pixel whose radiance disagrees with
the reference by more than the noise allows (where both see it well), or with the neighbouring
shot towards the reference (where the reference is clipped or black), gets weight 0. The masks
are cleaned and feathered so no seams appear.
"""
from __future__ import annotations

import cv2
import numpy as np

from .response import hat


def _lin(images, g, times):
    """Per shot: ln E estimate (H, W, 3) and weight (H, W, 3)."""
    lnE, W = [], []
    for im, t in zip(images, times):
        z = im.astype(np.int64)
        lnE.append(np.stack([g[c][z[..., c]] for c in range(3)], axis=-1) - np.log(t))
        W.append(hat(z))
    return lnE, W


def ghost_masks(images, g, times, ref, thresh=0.6, valid=(12, 243)):
    """Per shot, True where it disagrees with the reference (moving things)."""
    lnE, _ = _lin(images, g, times)
    lum = [e.mean(2) for e in lnE]
    ok = [(im.min(2) > valid[0]) & (im.max(2) < valid[1]) for im in images]
    masks = [np.zeros(images[0].shape[:2], bool) for _ in images]
    order = list(range(ref - 1, -1, -1)) + list(range(ref + 1, len(images)))
    for j in order:
        nb = j + 1 if j < ref else j - 1           # neighbour towards the reference
        bad = np.zeros_like(masks[j])
        # compare with the reference where both see the pixel well, else with the neighbour
        both = ok[j] & ok[ref]
        bad |= both & (np.abs(lum[j] - lum[ref]) > thresh)
        via = ok[j] & ~ok[ref] & ok[nb] & ~masks[nb]
        bad |= via & (np.abs(lum[j] - lum[nb]) > thresh)
        # the reference is clipped here, but this shot is fine and its neighbour flagged a ghost
        bad |= ok[j] & ~ok[ref] & masks[nb]
        bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bad = cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        masks[j] = bad
    return masks


def merge(images, g, times, weights="snr", deghost=False, ref=None, ghost_thresh=0.6):
    """Radiance map (H, W, 3) float32 (relative units: arbitrary scale) + debug dict."""
    ref = len(images) // 2 if ref is None else ref
    lnE, W = _lin(images, g, times)
    if weights == "snr":
        W = [w * t for w, t in zip(W, times)]
    masks = None
    if deghost:
        masks = ghost_masks(images, g, times, ref, ghost_thresh)
        for j, m in enumerate(masks):
            if j == ref:
                continue
            soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
            W[j] = W[j] * (1 - np.clip(soft * 1.5, 0, 1))[..., None]
    num = sum(w * e for w, e in zip(W, lnE))
    den = sum(W)
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-12), 0.0)
    # fully clipped / fully black everywhere: shortest / longest exposure as the best guess
    order = np.argsort(times)
    allhi = np.all(np.stack([im.min(2) >= 250 for im in images]), 0)
    alllo = np.all(np.stack([im.max(2) <= 5 for im in images]), 0)
    if deghost:   # ... but from the reference, so a moving thing is not brought back
        out[(den.max(2) <= 1e-6) & ~allhi & ~alllo] = lnE[ref][(den.max(2) <= 1e-6) & ~allhi & ~alllo]
    out[allhi] = lnE[order[0]][allhi]
    out[alllo] = lnE[order[-1]][alllo]
    # a single channel clipped (or black) in every shot - e.g. the blue rim of the sun's glow -
    # has no weight at all: take it from the shortest (bright) or longest (dark) shot
    mean_z = np.mean(np.stack(images).astype(np.float32), axis=0)
    for c in range(3):
        none = (den[..., c] <= 1e-6) & ~allhi & ~alllo
        if none.any():
            bright = none & (mean_z[..., c] >= 128)
            dark = none & (mean_z[..., c] < 128)
            out[..., c][bright] = lnE[order[0]][..., c][bright]
            out[..., c][dark] = lnE[order[-1]][..., c][dark]
    return np.exp(out).astype(np.float32), {"ghost_masks": masks}
