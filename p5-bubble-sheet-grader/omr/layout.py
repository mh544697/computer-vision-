"""Check that a rectified photo really is a sheet of this template, and recover
the page position when one corner marker is hidden.

Why: the four corner markers alone cannot tell a correct sheet from
  * a sheet printed from a *different* template (more options, more ID digits ...),
  * a page where one marker is covered by a thumb and some other dark square
    (an ID box, a filled bubble) was taken as the fourth marker.
Both used to be graded silently. The printed bubble rings are the evidence: a
correct sheet has a ring at every template bubble and none just beyond the
template's grid.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from .template import Template


def ring_evidence(gray, centres, r_px, ppm, tol_mm=1.0, thr=10.0):
    """For each centre (px in the rectified page): is there a printed ring there?

    A ring is darker on its outline (r +- 0.25 mm) than 1.3 mm outside it. Each
    bubble may sit up to tol_mm from its template position (paper curl).
    Returns (has_ring bool array, best offset px (N, 2), visible fraction of the ring (N,)).
    The visible fraction (share of the 24 points round the ring that are darker than
    outside) is ~1 on any real bubble and drops when a finger covers part of it.
    """
    centres = np.asarray(centres, np.float64).reshape(-1, 2)
    if len(centres) == 0:
        return np.zeros(0, bool), np.zeros((0, 2)), np.zeros(0)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    best = np.full(len(centres), -1e9)
    best_off = np.zeros((len(centres), 2))
    best_vis = np.zeros(len(centres))
    offs = np.arange(-tol_mm, tol_mm + 1e-6, 0.5) * ppm
    g = gray.astype(np.float32)

    def samp(c, rad):
        xs = (c[:, :1] + rad * ca).astype(np.float32)
        ys = (c[:, 1:] + rad * sa).astype(np.float32)
        return cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    for ox in offs:
        for oy in offs:
            c = centres + (ox, oy)
            ring = np.minimum(samp(c, r_px), np.minimum(samp(c, r_px - 0.25 * ppm), samp(c, r_px + 0.25 * ppm)))
            per_point = samp(c, r_px + 1.3 * ppm) - ring
            contrast = per_point.mean(1)
            better = contrast > best
            best[better] = contrast[better]
            best_off[better] = (ox, oy)
            best_vis[better] = (per_point[better] > thr / 2).mean(1)
    return best > thr, best_off, best_vis


def _groups(t: Template):
    """Template bubbles grouped (option columns, blocks of 10 rows, ID digits) and
    the positions just beyond the grid (one more option, row, ID digit)."""
    q = np.array(t.questions, np.float64)            # (nq, no, 2)
    groups = {}
    for o in range(q.shape[1]):
        groups[f"option {t.options[o]}"] = q[:, o]
    for b in range(0, t.n_questions, 10):
        groups[f"questions {b + 1}-{min(b + 10, t.n_questions)}"] = q[b:b + 10].reshape(-1, 2)
    idb = np.array(t.id_bubbles, np.float64).reshape(-1, 10, 2) if t.id_digits else np.zeros((0, 10, 2))
    for d in range(t.id_digits):
        groups[f"ID digit {d + 1}"] = idb[d]

    dx = q[0, 1, 0] - q[0, 0, 0] if q.shape[1] > 1 else 8.4
    extras = {"an extra option column": q[:, -1] + (dx, 0)}
    cols = {}
    for row in q:
        cols.setdefault(round(row[0, 0], 1), []).append(row)
    rows_below, rows_above = [], []
    for rows in cols.values():
        dy = rows[1][0, 1] - rows[0][0, 1] if len(rows) > 1 else 7.8
        rows_below += list(rows[-1] + (0, dy))
        rows_above += list(rows[0] - (0, dy))
    extras["extra question rows"] = np.array(rows_below)
    # the grid repeats, so a page found one row too high still puts a ring under almost
    # every template bubble; the empty row above the first question tells it apart
    extras["a question row above question 1"] = np.array(rows_above)
    if t.id_digits:
        ddx = idb[1, 0, 0] - idb[0, 0, 0] if t.id_digits > 1 else 9.0
        extras["an extra ID digit"] = idb[-1] + (ddx, 0)
    # drop extra positions that fall on printed text (question numbers, ID boxes) or off the page
    text = [(row[0, 0] - 8.5, row[0, 1]) for row in q]
    if t.id_digits:
        text += [(c[0, 0], c[0, 1] - 5.25) for c in idb]
    text = np.array(text)
    W, H = t.page_mm
    for k, pts in list(extras.items()):
        keep = [(x, y) for x, y in pts if 8 < x < W - 8 and 8 < y < H - 14
                and np.min(np.hypot(*(text - (x, y)).T)) > 6.0]
        if len(keep) >= 3:
            extras[k] = np.array(keep)
        else:
            del extras[k]
    return groups, extras


def check_layout(gray, t: Template, ppm, min_cover=0.75, max_extra=0.6):
    """-> (ok, reason, coverage, details). gray = flattened rectified page."""
    groups, extras = _groups(t)
    r_px = t.bubble_r * ppm
    names = list(groups) + list(extras)
    sets = [groups[k] for k in groups] + [extras[k] for k in extras]
    ok = ring_evidence(gray, np.concatenate(sets) * ppm, r_px, ppm)[0]   # one batched pass
    frac, i = {}, 0
    for k, pts in zip(names, sets):
        frac[k] = float(ok[i:i + len(pts)].mean())
        i += len(pts)
    cover = {k: frac[k] for k in groups}
    extra = {k: frac[k] for k in extras}
    total = float(np.mean(list(cover.values()))) if cover else 0.0
    missing = [k for k, v in cover.items() if v < min_cover]
    surplus = [k for k, v in extra.items() if v >= max_extra]
    details = {"coverage": cover, "extras": extra}
    if total < 0.5:
        return False, "the printed bubbles do not line up with the template", total, details
    if missing or surplus:
        def names(ks):
            return ", ".join(ks[:3]) + (f" (+{len(ks) - 3} more)" if len(ks) > 3 else "")
        why = []
        if missing:
            why.append("the template has " + names(missing) + " but the sheet does not")
        if surplus:
            why.append("the sheet has " + names(surplus) + " that the template does not")
        return False, "sheet and template differ (" + "; ".join(why) + "): wrong --template?", total, details
    return True, "", total, details


def marker_triples(cands, t: Template, max_cands=9):
    """Page hypotheses from 3 visible markers (the 4th hidden or not found).

    cands: [(centre_px, area, hollow)]. Yields (4x2 photo points TL,TR,BR,BL, missing index).
    The three markers form an L. The arm lengths tell the width arm from the height arm,
    and the sign of their cross product tells {TL,BR} from {TR,BL} as the elbow. The
    remaining 180 degree ambiguity is left to the ring check (or the hollow marker)."""
    M = np.array(t.markers, np.float64)
    Wm = np.linalg.norm(M[1] - M[0])
    Hm = np.linalg.norm(M[3] - M[0])
    cands = sorted(cands, key=lambda c: -c[1])[:max_cands]
    # elbow -> (width-arm corner, height-arm corner, missing corner)
    pos = {0: (1, 3, 2), 2: (3, 1, 0)}      # cross > 0
    neg = {1: (0, 2, 3), 3: (2, 0, 1)}      # cross < 0
    for tri in combinations(range(len(cands)), 3):
        areas = [cands[k][1] for k in tri]
        if max(areas) / min(areas) > 2.2:
            continue
        P = [np.asarray(cands[k][0], np.float64) for k in tri]
        side = np.sqrt(np.median(areas))
        for e in range(3):
            a, b = [k for k in range(3) if k != e]
            u, v = P[a] - P[e], P[b] - P[e]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu == 0 or nv == 0 or abs(np.dot(u, v)) / (nu * nv) > 0.5:
                continue
            # which arm is the page width: the ratio must match the template within 30%
            if abs((nv / nu) / (Hm / Wm) - 1) < 0.3:
                wa, ha, wl = a, b, nu
            elif abs((nu / nv) / (Hm / Wm) - 1) < 0.3:
                wa, ha, wl = b, a, nv
            else:
                continue
            if not 0.5 < (wl / side) / (Wm / t.marker_mm) < 2.0:
                continue
            uw, vh = P[wa] - P[e], P[ha] - P[e]
            cross = uw[0] * vh[1] - uw[1] * vh[0]
            for elbow, (wc, hc, miss) in (pos if cross > 0 else neg).items():
                hollow = {elbow: cands[tri[e]][2], wc: cands[tri[wa]][2], hc: cands[tri[ha]][2]}
                if any(hollow.values()) and not hollow.get(0, False):
                    continue    # the hollow marker can only be top-left
                src = np.float32([M[elbow], M[wc], M[hc]])
                dst = np.float32([P[e], P[wa], P[ha]])
                A = cv2.getAffineTransform(src, dst)
                pts = np.zeros((4, 2))
                pts[elbow], pts[wc], pts[hc] = P[e], P[wa], P[ha]
                pts[miss] = A @ np.r_[M[miss], 1.0]
                yield pts, miss


def refine_on_rings(gray, H, t: Template, ppm, tol_mm=2.0):
    """Re-fit the photo->page homography on the printed rings found near their template
    positions (fixes the perspective error of a 3-marker affine estimate)."""
    pts = np.array([[x, y] for *_, x, y in t.all_bubbles()], np.float64) * ppm
    ok, off, _ = ring_evidence(gray, pts, t.bubble_r * ppm, ppm, tol_mm=tol_mm)
    if ok.sum() < 12:
        return H
    found_page = pts[ok] + off[ok]
    src = cv2.perspectiveTransform(found_page[None], np.linalg.inv(H))[0]
    # RANSAC draws from OpenCV's global random state; seed it so that the same photo is
    # always read the same way, whatever ran before
    cv2.setRNGSeed(381)
    H2, _ = cv2.findHomography(src, pts[ok], cv2.RANSAC, 0.6 * ppm, maxIters=4000, confidence=0.999)
    return H if H2 is None else H2
