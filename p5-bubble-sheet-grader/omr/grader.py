"""Read one photographed answer sheet.

  photo -> 4 corner fiducials (hollow one = top-left, so orientation is known)
  -> homography to the template's page at P px/mm -> illumination flattening
  -> adaptive threshold -> bubble contours (to snap each template bubble onto
  the printed ring) -> fill ratio of every bubble -> marked / blank / unclear
  -> one response per question (or a review flag) -> score
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .layout import check_layout, marker_triples, refine_on_rings, ring_evidence
from .template import Template


@dataclass
class GradeConfig:
    ppm: float = 6.0          # resolution of the rectified page (px per mm)
    inner: float = 0.70       # fill is measured inside this fraction of the bubble radius
    fill_hi: float = 0.55     # fill ratio >= this: marked
    fill_lo: float = 0.12     # fill ratio <= this: empty; in between: unclear -> review ...
    dark_lo: float = 0.19     # ... but only if the bubble is also this dark (most erasure residue is lighter)
    snap: bool = True         # align bubbles to detected ring contours


@dataclass
class SheetResult:
    responses: list            # per question: 'A'.. | '' blank | '*' multiple | '?' unclear
    student_id: str            # digits, '?' where unreadable
    fill: np.ndarray           # (n_questions, n_options) fill ratios
    id_fill: np.ndarray        # (digits, 10)
    flags: list                # human-readable review reasons
    rectified: np.ndarray      # rectified page (grey)
    H: np.ndarray              # photo -> page homography
    upside_down: bool
    snap_px: float             # median bubble alignment correction (px), a quality indicator
    score: int | None = None
    correct: list = field(default_factory=list)


# ---- fiducials ------------------------------------------------------------------
def find_markers(img):
    """Four dark squares; the one with a white hole is the top-left marker.

    Returns (corners TL, TR, BR, BL in photo pixels, orientation_known).
    """
    return _best_four(marker_candidates(img))


def marker_candidates(img):
    """Dark, filled, square blobs: [(centre px, area px^2, hollow)] in photo pixels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    s = 1400 / max(h, w)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    blk = int(min(small.shape) / 8) | 1
    binv = cv2.adaptiveThreshold(cv2.GaussianBlur(small, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, blk, 18)
    cnts, hier = cv2.findContours(binv, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    area_img = small.shape[0] * small.shape[1]
    cands = []
    for i, c in enumerate(cnts):
        a = cv2.contourArea(c)
        if not 0.00015 * area_img < a < 0.01 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.06 * peri, True)
        if len(ap) != 4 or not cv2.isContourConvex(ap):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) == 0 or not 0.7 < rw / rh < 1.43:
            continue
        if a / max(cv2.contourArea(cv2.convexHull(c)), 1) < 0.9:
            continue
        hollow = False
        child = hier[i][2]
        while child != -1:
            ca = cv2.contourArea(cnts[child])
            if 0.08 * a < ca < 0.45 * a:
                hollow = True
            child = hier[child][0]
        if hier[i][3] != -1 and cv2.contourArea(cnts[hier[i][3]]) < 1.2 * a:
            continue  # this is the hole inside a marker, not a marker
        m = cv2.moments(c)
        cands.append((np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) / s, a / s ** 2, hollow))
    return cands


def _best_four(cands):
    if len(cands) < 4:
        return None, False
    # choose the 4 similar-sized squares spanning the largest quadrilateral
    cands.sort(key=lambda t: -t[1])
    cands = cands[:12]
    best, best_area = None, 0
    from itertools import combinations
    for combo in combinations(range(len(cands)), 4):
        areas = [cands[k][1] for k in combo]
        if max(areas) / min(areas) > 2.2:
            continue
        pts = np.array([cands[k][0] for k in combo], np.float32)
        hull = cv2.convexHull(pts)
        if len(hull) != 4:
            continue
        ar = cv2.contourArea(hull)
        if ar > best_area:
            best, best_area = combo, ar
    if best is None:
        return None, False
    pts = np.array([cands[k][0] for k in best])
    hollow = [cands[k][2] for k in best]
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))  # clockwise on screen
    pts = pts[order]
    hollow = [hollow[k] for k in order]
    known = sum(hollow) == 1
    start = hollow.index(True) if known else int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    return pts, known


def rectify(img, markers, t: Template, ppm):
    dst = np.float32(t.markers) * ppm
    H = cv2.getPerspectiveTransform(markers.astype(np.float32), dst)
    return warp(img, H, t, ppm), H


def warp(img, H, t: Template, ppm):
    W, Hh = int(t.page_mm[0] * ppm), int(t.page_mm[1] * ppm)
    return cv2.warpPerspective(img, H, (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _flat_gray(page, fast=False):
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    if not fast:
        return flatten(g)
    # search only: paper brightness estimated at quarter size (about 30x quicker)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(5, (min(small.shape) // 40) | 1)
    bg = cv2.medianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), k | 1)
    return cv2.divide(g, cv2.resize(bg, g.shape[::-1], interpolation=cv2.INTER_LINEAR), scale=255)


def _from_three_markers(img, cands, t: Template, ppm):
    """Best page fit from an L of 3 markers, or None. The affine guess from 3 markers is
    refined on the printed rings; because the bubble grid repeats, a fit one row or one
    option off is also tried and the fit must be the *only* one that passes."""
    def fit(H, tols):
        g = _flat_gray(warp(img, H, t, ppm), fast=True)
        for tol in tols:
            H = refine_on_rings(g, H, t, ppm, tol_mm=tol)
            g = _flat_gray(warp(img, H, t, ppm), fast=True)
        return H, g

    q = np.array(t.questions, np.float64)
    dx = (q[0, 1, 0] - q[0, 0, 0]) if q.shape[1] > 1 else 8.4
    dy = (q[1, 0, 1] - q[0, 0, 1]) if len(q) > 1 else 7.8
    screened = []
    for pts, miss in marker_triples(cands, t):
        H0 = cv2.getPerspectiveTransform(pts.astype(np.float32), np.float32(t.markers) * ppm)
        H, g = fit(H0, (4.0,))
        screened.append((check_layout(g, t, ppm)[2], H, miss))
    screened.sort(key=lambda r: -r[0])
    for cov0, H, miss in screened[:3]:
        if cov0 < 0.4:
            break
        H, _ = fit(H, (3.0, 2.0, 1.0))
        passing = []
        for sx, sy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)):
            T = np.array([[1, 0, -sx * dx * ppm], [0, 1, -sy * dy * ppm], [0, 0, 1]])
            H2, g2 = fit(T @ H, (1.0,))
            ok, _, cov, _ = check_layout(g2, t, ppm)
            if ok:
                passing.append((cov, H2, g2))
        passing.sort(key=lambda r: -r[0])
        if len(passing) == 1 or (len(passing) > 1 and passing[0][0] - passing[1][0] > 0.05):
            H = passing[0][1]
            gray = _flat_gray(warp(img, H, t, ppm))         # full-quality flattening for reading
            if check_layout(gray, t, ppm)[0]:
                return H, gray, miss
    return None


def locate_page(img, t: Template, ppm):
    """Photo -> (H photo->page, flattened rectified grey page, flags).

    The 4 markers give the first guess; the printed bubble rings must then line
    up with the template (layout.check_layout). If they don't, the page is tried
    from every L of 3 markers (one marker hidden), refined on the rings."""
    cands = marker_candidates(img)
    four, known = _best_four(cands)
    first_reason = None
    if four is not None:
        H = cv2.getPerspectiveTransform(four.astype(np.float32), np.float32(t.markers) * ppm)
        gray = _flat_gray(warp(img, H, t, ppm))
        ok, why, cover, _ = check_layout(gray, t, ppm)
        if ok:
            return H, gray, [] if known else ["orientation marker not found: assumed upright"], four
        first_reason = (why, cover)
    best = _from_three_markers(img, cands, t, ppm)
    if best is not None:
        H, gray, miss = best
        corners = cv2.perspectiveTransform((np.float64(t.markers) * ppm)[None], np.linalg.inv(H))[0]
        name = ("top-left", "top-right", "bottom-right", "bottom-left")[miss]
        return H, gray, [f"{name} corner marker hidden or not found: page located from the other 3 "
                         f"and the printed bubbles (check this sheet)"], corners
    if first_reason and first_reason[1] >= 0.5:
        raise RuntimeError(first_reason[0])
    if four is None and len(cands) < 3:
        raise RuntimeError("could not find the corner markers (is the whole sheet in the photo?)")
    raise RuntimeError("could not line the sheet up with the template: a corner marker may be hidden, "
                       "or this is not a sheet of this template")


def flatten(gray):
    """Divide by the estimated paper brightness: removes shadows and light gradients."""
    k = max(15, (min(gray.shape) // 40) | 1)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), k | 1)
    return cv2.divide(gray, bg, scale=255)


# ---- bubbles --------------------------------------------------------------------
def snap_bubbles(binv, centres, r_px):
    """Move each template bubble onto the nearest detected round contour.

    The homography from four corner markers is exact for a flat sheet; a
    curled sheet bends between the markers. Printed rings and filled bubbles
    are found as round contours and pull the template positions onto them;
    bubbles without a contour borrow the median shift of their neighbours."""
    cnts, _ = cv2.findContours(binv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    target = np.pi * r_px ** 2
    found = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not 0.55 * target < a < 1.7 * target:
            continue
        p = cv2.arcLength(c, True)
        if p == 0 or 4 * np.pi * a / p ** 2 < 0.65:
            continue
        m = cv2.moments(c)
        found.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    shifts = np.full((len(centres), 2), np.nan)
    if found:
        found = np.array(found)
        for i, c in enumerate(centres):
            d = np.linalg.norm(found - c, axis=1)
            k = int(np.argmin(d))
            if d[k] < 0.6 * r_px:
                shifts[i] = found[k] - c
    ok = ~np.isnan(shifts[:, 0])
    out = centres.copy()
    if ok.sum() >= 3:
        for i in range(len(centres)):
            if ok[i]:
                out[i] = centres[i] + shifts[i]
            else:
                d = np.linalg.norm(centres[ok] - centres[i], axis=1)
                near = np.argsort(d)[:6]
                out[i] = centres[i] + np.median(shifts[ok][near], axis=0)
    med = float(np.median(np.linalg.norm(shifts[ok], axis=1))) if ok.any() else 0.0
    return out, med


def fill_ratios(binv, gray, centres, r_px, inner):
    """Per bubble, inside the inner disc: the fraction of ink pixels (fill) and
    the mean darkness 1 - grey/255 (separates a faint pencil mark from the light
    grey residue an eraser leaves, which can cover a similar area)."""
    rr = inner * r_px
    k = int(np.ceil(rr)) + 1
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    fill, dark = np.zeros(len(centres)), np.zeros(len(centres))
    for i, (cx, cy) in enumerate(centres):
        x0, y0 = int(round(cx)), int(round(cy))
        win = binv[y0 - k:y0 + k + 1, x0 - k:x0 + k + 1]
        if win.shape != yy.shape:
            continue
        disc = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2 <= rr ** 2
        fill[i] = (win[disc] > 0).mean()
        dark[i] = 1 - gray[y0 - k:y0 + k + 1, x0 - k:x0 + k + 1][disc].mean() / 255
    return fill, dark


def decide(fills, dark, cfg: GradeConfig, labels):
    """One row of bubbles -> (response, reason or '')."""
    marked = np.flatnonzero(fills >= cfg.fill_hi)
    unclear = np.flatnonzero((fills > cfg.fill_lo) & (fills < cfg.fill_hi) & (dark >= cfg.dark_lo))
    # Erasure residue is light grey and is removed by the ink floor before this
    # point, so anything left between the two thresholds is a real but
    # incomplete mark: never guess around it, send it to a human.
    if len(marked) == 1:
        if len(unclear):
            return "?", f"mark on {labels[marked[0]]} plus a partial mark on " + "+".join(labels[u] for u in unclear)
        return labels[marked[0]], ""
    if len(marked) > 1:
        return "*", "multiple marks: " + "+".join(labels[m] for m in marked)
    if len(unclear):
        return "?", "faint or partial mark on " + "+".join(labels[u] for u in unclear)
    return "", ""


def read_sheet(img, t: Template, cfg: GradeConfig | None = None) -> SheetResult:
    cfg = cfg or GradeConfig()
    if img is None or img.size == 0 or min(img.shape[:2]) < 200:
        raise RuntimeError("not a readable photo (empty, unreadable or tiny)")
    H, gray, page_flags, markers = locate_page(img, t, cfg.ppm)
    r_px = t.bubble_r * cfg.ppm
    blk = int(4 * r_px) | 1
    binv = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, blk, 12)
    # an absolute floor too: very light marks (erasure residue) must not count as ink
    binv &= (gray < 170).astype(np.uint8) * 255
    bubbles = t.all_bubbles()
    centres = np.array([[x * cfg.ppm, y * cfg.ppm] for *_, x, y in bubbles])
    snap = 0.0
    if cfg.snap:
        centres, snap = snap_bubbles(binv, centres, r_px)
    f, dk = fill_ratios(binv, gray, centres, r_px, cfg.inner)
    nq, no = t.n_questions, len(t.options)
    fill = f[:nq * no].reshape(nq, no)
    dark = dk[:nq * no].reshape(nq, no)
    id_fill = f[nq * no:].reshape(t.id_digits, 10) if t.id_digits else np.zeros((0, 10))
    id_dark = dk[nq * no:].reshape(t.id_digits, 10) if t.id_digits else np.zeros((0, 10))
    # a bubble with neither a visible printed ring nor ink is hidden (finger, shadow,
    # outside the photo), not blank: reading it as blank would be a silent error
    _, _, visible = ring_evidence(gray, centres, r_px, cfg.ppm)
    hidden = (visible < 0.75) & (f < cfg.fill_hi)
    q_hidden = hidden[:nq * no].reshape(nq, no)
    id_hidden = hidden[nq * no:].reshape(t.id_digits, 10) if t.id_digits else np.zeros((0, 10), bool)
    flags = list(page_flags)
    responses = []
    for q in range(nq):
        resp, why = decide(fill[q], dark[q], cfg, t.options)
        if q_hidden[q].any() and resp != "*":
            resp, why = "?", "cannot see " + "+".join(t.options[o] for o in np.flatnonzero(q_hidden[q])) + \
                (f" (marked {resp})" if resp not in ("", "?") else "") + ": covered or outside the photo?"
        responses.append(resp)
        if why:
            flags.append(f"Q{q + 1}: {why}")
    sid = ""
    for d in range(t.id_digits):
        resp, why = decide(id_fill[d], id_dark[d], cfg, "0123456789")
        if id_hidden[d].any() and resp in ("", "?"):
            why = why or "part of this column cannot be seen: covered or outside the photo?"
        sid += resp if resp and resp not in ("*", "?") else "?"
        if why or not resp:
            flags.append(f"ID digit {d + 1}: {why or 'empty'}")
    if all(r == "" for r in responses):
        flags.insert(0, "no answers marked at all (blank sheet, or very light marks?)")
    upside = bool(markers[0][1] > markers[2][1])
    res = SheetResult(responses, sid, fill, id_fill, flags, gray, H, upside, snap)
    res.dark = dark
    return res


def score(res: SheetResult, key: str):
    res.correct = [r == k for r, k in zip(res.responses, key)]
    res.score = int(sum(res.correct))
    return res.score
