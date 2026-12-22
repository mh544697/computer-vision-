"""Find the fruit: what does not look like the table.

1. Table model from the photo's border band and a ring around the card (fruit is assumed
   not to touch the frame edge; fruit that does is reported as cut off): its chromaticity
   (Mahalanobis) and a smooth brightness surface.
2. Fruit = chromaticity well outside the table's own spread, or much darker / brighter than
   the table there.
   Soft shadows keep the table's chromaticity and are only somewhat darker: they stay table.
3. Whole-photo GrabCut seeded by that mask grows fruit the colour test only half found.
4. Clean-up, then split touching fruit: components that are clearly not convex are cut
   by a watershed on the distance transform (h-maxima markers).
5. Optional GrabCut per fruit, started from that mask (sure fruit inside, sure table
   outside a ring), which fixes ragged edges where fruit and table colours are close.
"""
from __future__ import annotations

import cv2
import numpy as np


def _table_samples(shape, card_quad, border=0.05):
    h, w = shape
    sample = np.zeros((h, w), np.uint8)
    b = int(border * min(h, w))
    sample[:b], sample[-b:], sample[:, :b], sample[:, -b:] = 1, 1, 1, 1
    if card_quad is not None:
        cm = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(cm, np.round(card_quad).astype(np.int32), 1)
        ring = cv2.dilate(cm, np.ones((61, 61), np.uint8)).astype(bool) & ~cv2.dilate(cm, np.ones((21, 21), np.uint8)).astype(bool)
        sample |= ring.astype(np.uint8)
    return sample


def table_model(img, card_quad=None):
    """Chromaticity distance from the table (H, W) and brightness relative to the table (H, W).

    Chromaticity = colour with brightness divided out (r, g of normalised rgb). A soft shadow
    keeps the table's chromaticity and is only darker, so it stays "table"; fruit differs in
    chromaticity, or (a brown date on a wooden table) is much darker than the table there."""
    h, w = img.shape[:2]
    f = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32) + 1.0
    V = f.sum(2)
    rg = np.dstack([f[..., 2] / V, f[..., 1] / V])
    sample = _table_samples((h, w), card_quad)
    ys, xs = np.nonzero(sample)
    idx = np.arange(0, len(ys), 5)
    ys, xs = ys[idx], xs[idx]
    X = rg[ys, xs]
    med = np.median(X, axis=0)
    d0 = np.linalg.norm(X - med, axis=1)
    keep = d0 < np.quantile(d0, 0.75)                # fruit cut by the frame edge also lies in the band
    mu, cov = X[keep].mean(0), np.cov(X[keep].T) + np.eye(2) * 1e-5
    Ci = np.linalg.inv(cov)
    Dv = rg.reshape(-1, 2) - mu
    Dc = np.sqrt(np.einsum("ij,jk,ik->i", Dv, Ci, Dv)).reshape(h, w)
    # smooth table brightness: quadratic surface fitted to the samples (light fall-off)
    xn, yn = xs[keep] / w - 0.5, ys[keep] / h - 0.5
    A = np.c_[np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn]
    coef, *_ = np.linalg.lstsq(A, np.log(V[ys[keep], xs[keep]]), rcond=None)
    gy, gx = np.mgrid[0:h, 0:w]
    gx, gy = gx / w - 0.5, gy / h - 0.5
    Vt = np.exp(coef[0] + coef[1] * gx + coef[2] * gy + coef[3] * gx * gx + coef[4] * gy * gy + coef[5] * gx * gy)
    return Dc, V / Vt, Dc[ys[keep], xs[keep]]


def grow_with_grabcut(img, fg, card_quad, Dc, rel, table_d, scale=0.5, iters=4):
    """Whole-photo GrabCut seeded by the colour mask: it learns the fruit's colours from the
    fruit that were found confidently and, with the edge term, pulls in fruit whose colour is
    close to the table's (a yellowish tomato on kraft paper) that the colour test only half found."""
    h, w = fg.shape
    sm = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    size = (sm.shape[1], sm.shape[0])
    f = cv2.resize(fg, size, interpolation=cv2.INTER_NEAREST)
    samp = cv2.resize(_table_samples((h, w), card_quad), size, interpolation=cv2.INTER_NEAREST)
    gc = np.full(f.shape, cv2.GC_PR_BGD, np.uint8)
    gc[samp > 0] = cv2.GC_BGD
    gc[cv2.dilate(f, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(f, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
    if card_quad is not None:
        cm = np.zeros(f.shape, np.uint8)
        cv2.fillConvexPoly(cm, np.round(np.asarray(card_quad) * scale).astype(np.int32), 1)
        gc[cv2.dilate(cm, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_BGD
    if not (gc == cv2.GC_FGD).any():
        return fg
    try:
        cv2.grabCut(sm, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fg
    g = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST) | fg


def foreground(img, card_quad=None, min_area=400, dark=0.38, bright=1.4, grow=False):
    """Binary fruit mask (uint8 0/255) and the chromaticity distance map."""
    Dc, rel, table_d = table_model(img, card_quad)
    h, w = Dc.shape
    excl = np.zeros((h, w), np.uint8)
    if card_quad is not None:
        cv2.fillConvexPoly(excl, np.round(card_quad).astype(np.int32), 255)
        excl = cv2.dilate(excl, np.ones((15, 15), np.uint8))
    # chromaticity threshold from the table's own spread, not Otsu: with red and green fruit in
    # the photo, Otsu splits the fruit from each other and drops the yellowish ones (measured:
    # table 99.9th pct 1.5, turning tomatoes 14-21, Otsu threshold 27)
    t_c = max(3.0 * float(np.quantile(table_d, 0.999)), 3.5)
    fg = (((Dc > t_c) | (rel < dark) | (rel > bright)) & (excl == 0)).astype(np.uint8) * 255
    k = max(3, int(round(min(h, w) / 300)) | 1)
    if grow:
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        fg = grow_with_grabcut(img, fg, card_quad, Dc, rel, table_d) & ~excl
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(fg)
    for c in cnts:                                     # fill holes (highlights, calyx), drop specks
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(out, [c], -1, 255, -1)
    return out, Dc


def split(mask, min_sep_px=12, solidity=0.94, h_frac=0.25):
    """Label image (0 = table) with touching fruit separated.

    A component that is nearly convex is one fruit. Otherwise: distance transform, one
    marker per peak that stands out by at least h (h-maxima: two touching fruit give two
    deep peaks, the small ripples along one elongated date do not), watershed on the
    inverted distance transform so the cut follows the neck between the fruit."""
    from skimage.measure import label as cc_label
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    n, lab = cv2.connectedComponents(mask)
    out = np.zeros(mask.shape, np.int32)
    nxt = 1
    for k in range(1, n):
        comp = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        sol = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
        if sol >= solidity:
            out[comp > 0] = nxt
            nxt += 1
            continue
        x, y, w, h = cv2.boundingRect(c)
        sub = comp[y:y + h, x:x + w]
        dt = cv2.distanceTransform(np.pad(sub, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        hh = max(2.0, h_frac * float(dt.max()), 0.5 * min_sep_px)
        markers = cc_label(h_maxima(dt, hh))
        if markers.max() <= 1:
            out[comp > 0] = nxt
            nxt += 1
            continue
        ws = watershed(-dt, markers, mask=sub > 0)
        for m in range(1, ws.max() + 1):
            region = ws == m
            if region.any():
                out[y:y + h, x:x + w][region] = nxt
                nxt += 1
    return out


def grabcut_refine(img, labels, iters=3, ring=12):
    """Refine every labelled fruit with GrabCut inside its own bounding box."""
    out = np.zeros_like(labels)
    h, w = labels.shape
    for k in range(1, labels.max() + 1):
        m = (labels == k).astype(np.uint8)
        if m.sum() == 0:
            continue
        x, y, bw, bh = cv2.boundingRect(m)
        x0, y0 = max(0, x - 3 * ring), max(0, y - 3 * ring)
        x1, y1 = min(w, x + bw + 3 * ring), min(h, y + bh + 3 * ring)
        sub = m[y0:y1, x0:x1]
        gc = np.full(sub.shape, cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(sub, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0] = cv2.GC_PR_BGD
        gc[sub > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(sub, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0] = cv2.GC_FGD
        others = (labels[y0:y1, x0:x1] > 0) & (labels[y0:y1, x0:x1] != k)
        gc[others] = cv2.GC_BGD                        # never grow into a neighbour
        try:
            cv2.grabCut(img[y0:y1, x0:x1], gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            out[y0:y1, x0:x1][sub > 0] = k
            continue
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        # keep the largest blob, fill holes
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
        if n > 1:
            fg = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fill = np.zeros_like(fg)
        cv2.drawContours(fill, cnts, -1, 1, -1)
        region = out[y0:y1, x0:x1]
        region[(fill > 0) & (region == 0)] = k
    return out
