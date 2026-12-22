"""Hand-held brackets: align the shots with (Median) Threshold Bitmaps (Ward 2003).

Different exposures can't be compared pixel by pixel (that's the point of bracketing), but
the *median threshold bitmap* - which pixels are brighter than the image's median - is almost
the same at every exposure. Align those bitmaps over an image pyramid (search +-1 px at each
level, so a 6-level pyramid covers +-63 px), ignoring pixels close to the median (noise).
"""
from __future__ import annotations

import cv2
import numpy as np


def _grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _bitmaps(g, exclude=4, thr=None):
    med = np.median(g) if thr is None else thr
    return g > med, np.abs(g.astype(np.int16) - int(med)) > exclude


def _common_percentile(a, b):
    """The percentile that is mid-grey in *both* frames. Ward's MTB uses the median, but in a
    frame shot 4 stops over, the median pixel is clipped white and the bitmap is noise. Ranks
    survive any monotone camera response, so thresholding both frames at the same percentile
    still selects the same scene points - as long as that percentile is unclipped in both."""
    best, bp = -1, 50
    for p in range(5, 96, 5):
        ta, tb = np.percentile(a, p), np.percentile(b, p)
        score = min(ta, 255 - ta, tb, 255 - tb)
        if score > best:
            best, bp = score, p
    return bp


def _shifted(b, dx, dy):
    return np.roll(np.roll(b, dy, axis=0), dx, axis=1)


def _xor_error(tb, eb, ib, ie, cx, cy):
    diff = (tb ^ _shifted(ib, cx, cy)) & eb & _shifted(ie, cx, cy)
    m = max(abs(cx), abs(cy)) + 1
    return int(diff[m:-m, m:-m].sum()), int((eb & _shifted(ie, cx, cy))[m:-m, m:-m].sum())


def mtb_shift(ref, img, levels=6, exclude=4):
    """Integer (dx, dy) that moves `img` onto `ref`, or (0, 0) if no shift clearly beats none
    (a nearly black or white frame gives a noise bitmap that 'matches' anywhere)."""
    pr, pi = [_grey(ref)], [_grey(img)]
    for _ in range(levels - 1):
        pr.append(cv2.resize(pr[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        pi.append(cv2.resize(pi[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    p = _common_percentile(pr[-1], pi[-1])
    dx = dy = 0
    for lv in range(levels - 1, -1, -1):
        tb, eb = _bitmaps(pr[lv], exclude, np.percentile(pr[lv], p))
        ib, ie = _bitmaps(pi[lv], exclude, np.percentile(pi[lv], p))
        best, bxy = None, (0, 0)
        for sy in (-1, 0, 1):
            for sx in (-1, 0, 1):
                cx, cy = dx + sx, dy + sy
                diff = (tb ^ _shifted(ib, cx, cy)) & eb & _shifted(ie, cx, cy)
                # ignore the wrapped border
                m = max(abs(cx), abs(cy)) + 1
                err = int(diff[m:-m, m:-m].sum())
                if best is None or err < best:
                    best, bxy = err, (cx, cy)
        dx, dy = bxy
        if lv:
            dx, dy = dx * 2, dy * 2
    tb, eb = _bitmaps(pr[0], exclude, np.percentile(pr[0], p))
    ib, ie = _bitmaps(pi[0], exclude, np.percentile(pi[0], p))
    e_best, n_best = _xor_error(tb, eb, ib, ie, dx, dy)
    e_zero, n_zero = _xor_error(tb, eb, ib, ie, 0, 0)
    if n_best < 0.02 * tb.size or e_best / max(n_best, 1) > 0.9 * e_zero / max(n_zero, 1):
        return 0, 0
    return dx, dy


def align(images, ref_index, levels=6):
    """Shift every image onto the reference. Each frame is matched to its neighbour towards
    the reference (exposures one step apart look alike) and the shifts are chained.
    Returns (aligned images, shifts [(dx, dy)])."""
    n = len(images)
    total = [(0, 0)] * n
    for k in list(range(ref_index - 1, -1, -1)) + list(range(ref_index + 1, n)):
        nb = k + 1 if k < ref_index else k - 1
        dx, dy = mtb_shift(images[nb], images[k], levels)
        total[k] = (total[nb][0] + dx, total[nb][1] + dy)
    out = []
    for im, (dx, dy) in zip(images, total):
        if dx == 0 and dy == 0:
            out.append(im)
            continue
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE))
    return out, total
