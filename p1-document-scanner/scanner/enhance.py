"""Post-processing that gives the rectified page its 'scanned' look."""
from __future__ import annotations

import cv2
import numpy as np

MODES = ("bw", "gray", "color", "none")


def flatten_illumination(channel: np.ndarray) -> np.ndarray:
    """Divide out the slowly varying background (shadows, light gradients).

    Dilation removes dark text, a large median blur gives the paper's
    brightness at every pixel, and dividing by it makes the paper uniformly
    white while keeping the ink.
    """
    k = max(3, (min(channel.shape[:2]) // 60) | 1)
    bg = cv2.dilate(channel, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.medianBlur(bg, min(255, (k * 4) | 1))
    out = cv2.divide(channel, bg, scale=255)
    return out


def flatten_illumination_soft(channel: np.ndarray) -> np.ndarray:
    """Gentler version for colour scans (ID cards, photos, coloured headers).

    The background is estimated on a small copy with a dilation as wide as a
    quarter of the page, so large dark areas (a header band, a portrait) are
    not mistaken for shadow; only the slow light fall-off is divided out.
    """
    h, w = channel.shape[:2]
    s = 64.0 / min(h, w)
    small = cv2.resize(channel, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    k = max(3, (min(small.shape) // 4) | 1)
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.divide(channel, np.maximum(bg, 1), scale=255)


def enhance(page_bgr: np.ndarray, mode: str = "bw") -> np.ndarray:
    if mode == "none":
        return page_bgr
    if mode == "color":
        chans = [flatten_illumination_soft(c) for c in cv2.split(page_bgr)]
        out = cv2.merge(chans)
        # mild contrast stretch so ink stays dark
        lut = np.clip((np.arange(256) - 25) * 255.0 / 215.0, 0, 255).astype(np.uint8)
        return cv2.LUT(out, lut)
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    flat = flatten_illumination(gray)
    if mode == "gray":
        lut = np.clip((np.arange(256) - 30) * 255.0 / 200.0, 0, 255).astype(np.uint8)
        return cv2.LUT(flat, lut)
    if mode == "bw":
        block = max(15, (min(flat.shape) // 40) | 1)
        return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, 12)
    raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
