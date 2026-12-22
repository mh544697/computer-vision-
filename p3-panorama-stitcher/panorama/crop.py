"""Largest axis-aligned rectangle inside the panorama's valid region."""
from __future__ import annotations

import cv2
import numpy as np


def _largest_rect_in_hist(h):
    best, stack = (0, 0, 0, 0), []  # area, left, right, height
    for i, v in enumerate(list(h) + [0]):
        start = i
        while stack and stack[-1][1] >= v:
            s, hv = stack.pop()
            if hv * (i - s) > best[0]:
                best = (hv * (i - s), s, i, hv)
            start = s
        stack.append((start, v))
    return best


def largest_valid_rect(mask, work=600):
    """Maximal rectangle of 1s (histogram/stack method) on a reduced mask."""
    H, W = mask.shape
    s = min(1.0, work / max(H, W))
    m = cv2.resize((mask > 0).astype(np.uint8), (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))  # stay safely inside after rescaling
    heights = np.zeros(m.shape[1], int)
    best = (0, 0, 0, 0, 0)
    for y in range(m.shape[0]):
        heights = np.where(m[y] > 0, heights + 1, 0)
        a, l, r, h = _largest_rect_in_hist(heights)
        if a > best[0]:
            best = (a, l, r, y - h + 1, y + 1)
    _, l, r, t, b = best
    return int(np.ceil(l / s)), int(np.ceil(t / s)), int(r / s), int(b / s)
