"""Back to a displayable 8-bit image.

reinhard   global photographic operator (Reinhard et al. 2002): scale the scene so its
           log-average luminance maps to `key`, then L / (1 + L) with a white point. One curve
           for the whole picture: natural, but a dark doorway stays dark.
durand     local (Durand & Dorsey 2002): split log-luminance into a base layer (bilateral
           filter: big structures, edges kept) and a detail layer; squeeze only the base layer
           into the display's range and add the detail back. Shadows and sky both keep texture.
fusion     exposure fusion (Mertens et al. 2007, OpenCV's MergeMertens): blend the 8-bit shots
           directly by contrast, saturation and well-exposedness; no radiance map at all.
"""
from __future__ import annotations

import cv2
import numpy as np


def luminance(rgb):
    b, g, r = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 0.0722 * b + 0.7152 * g + 0.2126 * r


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _colour(rad, L_in, L_out, saturation):
    ratio = rad / np.maximum(L_in, 1e-9)[..., None]
    return np.power(np.maximum(ratio, 0), saturation) * L_out[..., None]


def reinhard(rad, key=0.18, white=None, saturation=0.7):
    L = luminance(rad)
    Lavg = np.exp(np.mean(np.log(1e-6 + L)))
    Ls = key / Lavg * L
    Lw = np.percentile(Ls, 99.5) if white is None else white
    Ld = Ls * (1 + Ls / Lw ** 2) / (1 + Ls)
    out = _colour(rad, L, Ld, saturation)
    return (srgb_encode(out) * 255 + 0.5).astype(np.uint8)


def durand(rad, contrast=5.0, sigma_space=None, sigma_range=0.4, saturation=0.7, detail=1.0):
    L = luminance(rad)
    logL = np.log10(np.maximum(L, 1e-6)).astype(np.float32)
    s = sigma_space or 0.02 * max(L.shape)
    base = cv2.bilateralFilter(logL, d=-1, sigmaColor=sigma_range, sigmaSpace=s)
    det = logL - base
    lo, hi = np.percentile(base, 0.5), np.percentile(base, 99.5)
    k = np.log10(contrast) / max(hi - lo, 1e-6)
    out_log = (base - hi) * k + detail * det
    Ld = np.power(10.0, out_log) * 0.9
    out = _colour(rad, L, Ld, saturation)
    return (srgb_encode(out) * 255 + 0.5).astype(np.uint8)


def fusion(images):
    m = cv2.createMergeMertens().process([im for im in images])
    return np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)
