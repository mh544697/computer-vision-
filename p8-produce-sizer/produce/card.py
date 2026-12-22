"""The reference card (ID-1: 85.6 x 54 mm) and the table plane it defines.

Find the card (grey-level edges, a colour-edge fallback, and a check that all four sides
are real straight edges), refine its corners to sub-pixel accuracy, and solve the camera
pose relative to it (cv2.solvePnP, IPPE for planar targets). The card's corner becomes the
origin of the table frame (mm).
"""
from __future__ import annotations

import cv2
import numpy as np

ID1_MM = (85.6, 54.0)


def _order(q):
    q = np.asarray(q, float).reshape(-1, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]   # clockwise on screen
    return q


def _side_support(edges, q, n=40):
    h, w = edges.shape
    worst = 1.0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.12, 0.88, n)[:, None]
        p = np.round(a + t * (b - a)).astype(int)
        p[:, 0] = p[:, 0].clip(0, w - 1)
        p[:, 1] = p[:, 1].clip(0, h - 1)
        worst = min(worst, float((edges[p[:, 1], p[:, 0]] > 0).mean()))
    return worst


def find_card(img, card_mm=ID1_MM, aspect_tol=0.3):
    """Four corners (photo pixels) of the most card-like quadrilateral, or None."""
    c = card_candidates(img, card_mm, aspect_tol)
    return c[0] if c else None


def card_candidates(img, card_mm=ID1_MM, aspect_tol=0.3, top=15):
    """Card-like quadrilaterals (photo pixels), best first. The caller checks each with the
    camera: only a real card is an 85.6 x 54 mm rectangle under perspective."""
    h, w = img.shape[:2]
    s = 1000 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g0 = cv2.morphologyEx(cv2.GaussianBlur(gray, (5, 5), 0), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = cv2.normalize(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    chroma = cv2.morphologyEx(chroma, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    target = max(card_mm) / min(card_mm)
    found = []
    # a big grey closing fills the card's darker print (stripe, text) with card white: a printed
    # stripe as dark as the table otherwise splits the card into two thin rectangles
    g_big = cv2.morphologyEx(cv2.GaussianBlur(gray, (5, 5), 0), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    for g, lo, hi in ((g0, 40, 120), (g0, 20, 60), (g_big, 30, 90), (g0, 60, 180), (chroma, 20, 60), (g_big, 12, 36),
                      (g0, 10, 30)):
        e = cv2.dilate(cv2.Canny(g, lo, hi), np.ones((3, 3), np.uint8))
        e_wide = cv2.dilate(e, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:60]:
            area = cv2.contourArea(c)
            if not 0.004 * small.size / 3 < area < 0.4 * small.size / 3:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    break
            if len(ap) != 4 or not cv2.isContourConvex(ap):
                continue
            q = _order(ap)
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            ratio = max(sides[0] + sides[2], sides[1] + sides[3]) / min(sides[0] + sides[2], sides[1] + sides[3])
            if abs(ratio - target) / target > aspect_tol:
                continue
            sup = _side_support(e_wide, q)
            if sup < 0.65:
                continue
            # a card is bright and flat inside; fruit outlines are not
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
            inside = gray[cv2.erode(m, np.ones((5, 5), np.uint8)) > 0]
            if inside.size == 0 or np.percentile(inside, 60) < np.percentile(gray, 50):
                continue
            fill = area / max(cv2.contourArea(q.astype(np.float32)), 1)
            score = area * fill * sup * (1 - abs(ratio - target) / target)
            if all(np.abs(q / s - f).max() > 6 for _, f in found):
                found.append((score, q / s))
    found.sort(key=lambda t: -t[0])          # all edge maps contribute; the caller validates each
    return [f for _, f in found[:top]]


def refine_card(img, q, band=6):
    """Sub-pixel corners: strongest edge along normals of each side, line fit, intersections."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        offs = np.arange(-band, band + 0.5, 0.5)
        pts = []
        for t in np.linspace(0.15, 0.85, 40):
            p0 = a + t * (b - a)
            samp = p0 + offs[:, None] * n
            xs, ys = samp[:, 0].astype(np.float32)[None], samp[:, 1].astype(np.float32)[None]
            mag = np.abs(cv2.remap(gx, xs, ys, cv2.INTER_LINEAR)[0] * n[0] + cv2.remap(gy, xs, ys, cv2.INTER_LINEAR)[0] * n[1])
            k = int(np.argmax(mag))
            if 0 < k < len(mag) - 1:
                den = mag[k - 1] - 2 * mag[k] + mag[k + 1]
                k = k + (0.5 * (mag[k - 1] - mag[k + 1]) / den if den != 0 else 0)
            pts.append(p0 + np.interp(k, np.arange(len(offs)), offs) * n)
        vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        t = np.linalg.solve(np.c_[d1, -d2], p2 - p1)
        out.append(p1 + t[0] * d1)
    out = np.array(out)
    return out if np.abs(out - q).max() < 3 * band else q


def card_pose(corners, cam, card_mm=ID1_MM):
    """Camera pose in the card's frame. Returns (rvec, tvec, reprojection error px, corners ordered)."""
    q = _order(corners)
    # the first side must be a long one; with clockwise order and Z up, the frame is right-handed
    if np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2]) < np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3]):
        q = np.roll(q, -1, axis=0)
    obj = np.array([[0, 0, 0], [card_mm[0], 0, 0], [card_mm[0], card_mm[1], 0], [0, card_mm[1], 0]], np.float64)
    best = None
    for qq in (q, q[::-1]):                         # whichever winding puts the camera above the table
        ok, rvec, tvec = cv2.solvePnP(obj, qq.astype(np.float64), cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, qq.astype(np.float64), cam.K, cam.dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        above = (-R.T @ tvec).ravel()[2] > 0
        proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
        err = float(np.abs(proj.reshape(-1, 2) - qq).max())
        if above and (best is None or err < best[2]):
            best = (rvec, tvec, err, qq)
    if best is None:
        raise RuntimeError("card found, but no camera pose puts the camera above it")
    return best
