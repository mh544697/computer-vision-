"""Page / card corner detection: propose, refine, verify.

Several detectors each *propose* quadrilaterals (on a 1000 px copy):

  contour    - Canny edges (grey + colour) -> 4-sided contours (the classic pipeline)
  hough      - Hough lines -> every pair of near-parallel lines x every pair of
               the other direction -> intersections (stretch goal; survives a
               thumb over a corner or a broken outline)
  background - pixels that differ from the desk colour sampled on the border
  threshold  - Otsu segmentation of the bright page

Every proposal is then *refined* at up to 2400 px (RANSAC line fit to the
outline pixels along each side, intersect neighbours) and *verified*: the
share of each side that lies on edge pixels. The proposal whose weakest side is
best supported wins (the larger one when several are about equally good,
because a page's outline encloses its inner edges). If no proposal has real
edge evidence on all four sides, the answer is "none" rather than a guess.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import order_corners, quad_is_plausible

DETECT_SIDE = 1000  # proposals are made on a downscaled copy (speed, robustness)
REFINE_SIDE = 2400  # refinement / verification resolution cap (keeps 12+ MP photos fast)
MIN_CONFIDENCE = 0.35  # below this on the weakest side: no document found


@dataclass
class Detection:
    corners: np.ndarray            # (4, 2) float32, TL TR BR BL, full-res pixels
    method: str                    # contour | hough | background | threshold | none
    refined: bool = False
    confidence: float = 0.0        # edge support of the weakest side (0..1)
    debug: dict = field(default_factory=dict)


def _auto_canny(gray, sigma=0.33):
    v = float(np.median(gray))
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, max(hi, lo + 30))


def _prep(gray):
    """Blur and close away the printed text so only the page outline remains."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, k, iterations=3)


def _approx_quad(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:
            break
    return None


def _color_canny(small_bgr, lo, hi, channels=(0, 1, 2)):
    """Canny on the strongest gradient over the L, a, b channels.

    A grey-only edge map misses a cream page on a beige desk or a dark-red card
    header on a dark table; the colour channels still separate them.
    """
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    best_dx = best_dy = best_mag = None
    for k, ch in enumerate(cv2.split(lab)):
        if k not in channels:
            continue
        p = _prep(ch)
        dx = cv2.Sobel(p, cv2.CV_16S, 1, 0, ksize=3)
        dy = cv2.Sobel(p, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.add(cv2.convertScaleAbs(dx), cv2.convertScaleAbs(dy), dtype=cv2.CV_16U)
        if best_mag is None:
            best_dx, best_dy, best_mag = dx, dy, mag
        else:
            m = mag > best_mag
            best_dx = np.where(m, dx, best_dx)
            best_dy = np.where(m, dy, best_dy)
            best_mag = np.maximum(mag, best_mag)
    return cv2.Canny(best_dx, best_dy, lo, hi)


def _edge_maps(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return [_auto_canny(_prep(gray)), _color_canny(small, 60, 160), _color_canny(small, 25, 70),
            _color_canny(small, 20, 50, channels=(1, 2))]  # chroma only: ignores wood grain / shading


def _contour_candidates(small, edge_maps, k=3):
    """The k largest distinct plausible 4-sided contours over several edge maps."""
    found = []
    for edges in edge_maps:
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:12]:
            q = _approx_quad(c)
            if q is None or not quad_is_plausible(q, small.shape):
                continue
            found.append(order_corners(q))
    found.sort(key=lambda q: -cv2.contourArea(q))
    return _dedupe(found, small.shape)[:k]


def _dedupe(quads, shape, frac=0.02):
    tol = frac * np.hypot(*shape[:2])
    out = []
    for q in quads:
        if all(np.abs(q - o).max() > tol for o in out):
            out.append(q)
    return out


def _line_intersection(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def _hough_lines(edges, max_lines=14):
    """HoughLinesP segments merged into long lines: (rho, theta, support_px)."""
    h, w = edges.shape
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, 40, minLineLength=int(0.08 * min(h, w)), maxLineGap=12)
    if segs is None:
        return []
    groups = []
    for x1, y1, x2, y2 in sorted(segs.reshape(-1, 4).astype(float), key=lambda s_: -np.hypot(s_[2] - s_[0], s_[3] - s_[1])):
        th = np.arctan2(x1 - x2, y2 - y1) % np.pi
        n = np.array([np.cos(th), np.sin(th)])
        L = np.hypot(x2 - x1, y2 - y1)
        for g in groups:
            ng = np.array([np.cos(g[1]), np.sin(g[1])])
            if abs(n @ ng) > np.cos(np.radians(3)) and max(abs(np.array([x1, y1]) @ ng - g[0]),
                                                          abs(np.array([x2, y2]) @ ng - g[0])) < 8:
                g[2] += L
                break
        else:
            groups.append([np.array([x1, y1]) @ n, th, L])
    groups.sort(key=lambda g: -g[2])
    return groups[:max_lines]


def _hough_candidates(small, edge_maps, k=2):
    """Stretch goal: page corners as intersections of dominant edge lines.

    Lines are split into two orientation groups (around the strongest line and
    roughly perpendicular to it, allowing for perspective); every pair from one
    group with every pair from the other gives a quadrilateral, kept if
    plausible and ranked by how much of its outline lies on edges."""
    edges = edge_maps[0] | edge_maps[2]
    lines = _hough_lines(edges)
    if len(lines) < 4:
        return []
    t0 = lines[0][1]
    diff = lambda t: abs((t - t0 + np.pi / 2) % np.pi - np.pi / 2)  # noqa: E731
    A = [l for l in lines if diff(l[1]) < np.radians(35)][:6]
    B = [l for l in lines if diff(l[1]) > np.radians(55)][:6]
    dil = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    h, w = small.shape[:2]
    margin = 0.05 * max(h, w)
    scored = []
    for a1, a2 in _pairs(A):
        for b1, b2 in _pairs(B):
            pts = [_line_intersection(x[:2], y[:2]) for x in (a1, a2) for y in (b1, b2)]
            if any(p is None for p in pts):
                continue
            q = order_corners(np.array(pts))
            if (q[:, 0].min() < -margin or q[:, 1].min() < -margin or
                    q[:, 0].max() > w + margin or q[:, 1].max() > h + margin):
                continue
            if not quad_is_plausible(q, small.shape):
                continue
            scored.append((_side_support(dil, q), cv2.contourArea(q), q))
    scored.sort(key=lambda t: (-round(t[0], 1), -t[1]))
    return _dedupe([q for _, _, q in scored], small.shape)[:k]


def _pairs(L):
    return [(L[i], L[j]) for i in range(len(L)) for j in range(i + 1, len(L))]


def _by_threshold(small):
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[:, :, 0], (7, 7), 0)
    _, m = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, m
    c = max(cnts, key=cv2.contourArea)
    q = _approx_quad(c)
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    if not quad_is_plausible(q, small.shape):
        return None, m
    return q, m


def _by_background(small):
    """Segment whatever differs from the desk colour (estimated on the photo border).

    Catches the whole card when part of its outline is weak in every edge map,
    e.g. a dark-red header on a dark wooden desk.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    bw = max(4, int(0.03 * min(h, w)))
    border = np.concatenate([lab[:bw].reshape(-1, 3), lab[-bw:].reshape(-1, 3),
                             lab[:, :bw].reshape(-1, 3), lab[:, -bw:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    wts = np.array([0.5, 1.0, 1.0], np.float32)  # down-weight brightness (shading)
    dist = np.sqrt((((lab - bg) * wts) ** 2).sum(axis=2))
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, m
    q = _approx_quad(max(cnts, key=cv2.contourArea))
    if q is None or not quad_is_plausible(q, small.shape):
        return None, m
    return q, m


def _side_support(edges, quad, n=120):
    """Smallest fraction of each side's length that lies on an edge pixel."""
    q = order_corners(quad).astype(np.float64)
    h, w = edges.shape
    worst = 1.0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.1, 0.9, n)[:, None]
        p = np.round(a + t * (b - a)).astype(int)
        inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        hits = np.zeros(n, bool)
        hits[inside] = edges[p[inside, 1], p[inside, 0]] > 0
        worst = min(worst, hits.mean())
    return worst


def _ransac_line(pts, direction, iters=300, tol=1.5, max_angle_deg=8.0, rng=None):
    """Most-supported straight line through `pts`, roughly parallel to `direction`.

    Inside the search band there can be several parallel edges (a card's
    coloured header, a table border near the margin). Least squares would
    average them; RANSAC keeps the one with the most support, which is the
    page outline because it runs the full length of the side.
    """
    rng = rng or np.random.default_rng(0)
    n = len(pts)
    i = rng.integers(0, n, iters)
    j = rng.integers(0, n, iters)
    d = pts[j] - pts[i]
    L = np.linalg.norm(d, axis=1)
    ok = L > 5
    d, i, L = d[ok], i[ok], L[ok]
    if len(d) == 0:
        return None
    d = d / L[:, None]
    u = direction / np.linalg.norm(direction)
    ok = np.abs(d @ u) >= np.cos(np.radians(max_angle_deg))
    d, i = d[ok], i[ok]
    if len(d) == 0:
        return None
    normals = np.c_[-d[:, 1], d[:, 0]]
    c = (normals * pts[i]).sum(axis=1)
    dist = np.abs(pts @ normals.T - c[None, :])  # (n, k)
    support = (dist < tol).sum(axis=0)
    best = int(np.argmax(support))
    inl = pts[dist[:, best] < tol]
    if len(inl) < 10:
        return None
    vx, vy, x0, y0 = cv2.fitLine(inl.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy]), len(inl)


def _refine_edges(img_bgr):
    """Union of grey and colour edge maps used for refinement and verification."""
    return (_color_canny(img_bgr, 25, 70) | _color_canny(img_bgr, 20, 50, channels=(1, 2))
            | _auto_canny(_prep(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))))


def _refine(quad, pts, diag, band_frac=0.012, min_support=0.25, rng=None):
    """Fit a line to the outline pixels near each side (RANSAC); intersect neighbours.

    `pts` are the (x, y) edge pixels of the image. The 10% of each side next to
    the corners is ignored, which handles rounded card corners and a thumb
    holding the page."""
    q = order_corners(quad).astype(np.float64)
    band = max(3.0, band_frac * diag)
    rng = rng or np.random.default_rng(0)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = pts - a
        t = rel @ u / L
        sel = (t > 0.1) & (t < 0.9) & (np.abs(rel @ n) < band)
        P = pts[sel]
        if len(P) < 20:
            return q.astype(np.float32), False
        if len(P) > 6000:  # plenty for a line; keeps RANSAC fast on 12 MP photos
            P = P[rng.choice(len(P), 6000, replace=False)]
        fit = _ransac_line(P, d, rng=rng)
        if fit is None or fit[2] < min_support * 0.8 * L * min(1.0, 6000 / max(1, sel.sum())):
            return q.astype(np.float32), False
        lines.append(fit[:2])
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]  # side i-1 ends at corner i, side i starts there
        A = np.c_[d1, -d2]
        if abs(np.linalg.det(A)) < 1e-6:
            return q.astype(np.float32), False
        tt = np.linalg.solve(A, p2 - p1)
        out.append(p1 + tt[0] * d1)
    out = np.array(out)
    if np.max(np.linalg.norm(out - q, axis=1)) > 0.12 * diag:
        return q.astype(np.float32), False
    return order_corners(out), True


def _support(dil, quad, n=80):
    """Edge support of the weakest side and the mean over the four sides."""
    q = order_corners(quad).astype(np.float64)
    h, w = dil.shape
    per_side = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.1, 0.9, n)[:, None]
        p = np.round(a + t * (b - a)).astype(int)
        inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        hits = np.zeros(n, bool)
        hits[inside] = dil[p[inside, 1], p[inside, 0]] > 0
        per_side.append(hits.mean())
    return min(per_side), float(np.mean(per_side))


def refine_corners(img_bgr, quad, band_frac=0.012):
    """Public helper: refine one quad on an image (full resolution)."""
    pts = np.argwhere(_refine_edges(img_bgr) > 0)[:, ::-1].astype(np.float64)
    return _refine(quad, pts, float(np.hypot(*img_bgr.shape[:2])), band_frac)


def _outer_outline(scored, win, min_worst=0.4):
    """A card's coloured header (or a ruled margin) is a strong straight edge
    just inside the real outline, and it can out-score the real edge. If a
    somewhat larger proposal contains the winner, shares two corners with it and
    still has edge evidence on all four sides, it is the true outline."""
    qw = order_corners(win["q"])
    poly = None
    for c in sorted(scored, key=lambda c: -c["area"]):
        if c is win or c["worst"] < min_worst or not 1.05 * win["area"] < c["area"] < 1.5 * win["area"]:
            continue
        qc = order_corners(c["q"])
        tol = 0.025 * np.sqrt(c["area"])
        poly = qc.reshape(-1, 1, 2).astype(np.float32)
        inside = all(cv2.pointPolygonTest(poly, (float(x), float(y)), True) > -tol for x, y in qw)
        shared = int((np.linalg.norm(qw[:, None] - qc[None], axis=2).min(axis=1) < tol).sum())
        if inside and shared >= 2:
            return c
    return win


def detect_document(img, refine=True) -> Detection:
    h, w = img.shape[:2]
    s = DETECT_SIDE / max(h, w) if max(h, w) > DETECT_SIDE else 1.0
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    maps = _edge_maps(small)

    proposals = [(q, "contour") for q in _contour_candidates(small, maps)]
    proposals += [(q, "hough") for q in _hough_candidates(small, maps)]
    for name, fn in (("background", _by_background), ("threshold", _by_threshold)):
        q, _ = fn(small)
        if q is not None:
            proposals.append((order_corners(q), name))
    full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    if not proposals:
        return Detection(full, "none")

    # refinement / verification image
    r = min(1.0, REFINE_SIDE / max(h, w))
    ref = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA) if r < 1 else img
    edges = _refine_edges(ref)
    pts = np.argwhere(edges > 0)[:, ::-1].astype(np.float64)
    dil = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    diag = float(np.hypot(*ref.shape[:2]))
    scored = []
    for q, name in proposals:
        qr = order_corners(q / s * r)
        refined = False
        if refine:
            qr, refined = _refine(qr, pts, diag)
        if not quad_is_plausible(qr, ref.shape, min_area_frac=0.05):
            continue
        worst, mean = _support(dil, qr)
        scored.append(dict(q=qr, name=name, refined=refined, worst=worst, mean=mean,
                           area=cv2.contourArea(order_corners(qr))))
    if not scored:
        return Detection(full, "none", debug={"proposals": []})
    best = max(scored, key=lambda c: (c["worst"], c["mean"]))
    # among (nearly) equally well-supported outlines, the page is the outermost one
    near = [c for c in scored if c["worst"] >= best["worst"] - 0.08 and c["mean"] >= best["mean"] - 0.1]
    win = max(near, key=lambda c: c["area"])
    win = _outer_outline(scored, win)
    dbg = {"proposals": [(c["q"] / r, c["name"], round(c["worst"], 2)) for c in scored]}
    if win["worst"] < MIN_CONFIDENCE:
        return Detection(full, "none", confidence=float(win["worst"]), debug=dbg)
    return Detection(order_corners(win["q"] / r), win["name"], win["refined"], float(win["worst"]), dbg)


def draw_detection(img, det: Detection):
    vis = img.copy()
    t = max(2, int(0.004 * max(img.shape[:2])))
    colour = (0, 200, 0) if det.method != "none" else (0, 0, 255)
    cv2.polylines(vis, [np.round(det.corners).astype(np.int32).reshape(-1, 1, 2)], True, colour, t, cv2.LINE_AA)
    for (x, y), lab in zip(det.corners, ("TL", "TR", "BR", "BL")):
        cv2.circle(vis, (int(x), int(y)), 3 * t, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, lab, (int(x) + 4 * t, int(y) - 2 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 140, 255), t, cv2.LINE_AA)
    label = f"{det.method}{' + refined' if det.refined else ''}  conf {det.confidence:.2f}"
    cv2.putText(vis, label, (10 * t, 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * t, (0, 0, 0), 3 * t, cv2.LINE_AA)
    cv2.putText(vis, label, (10 * t, 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * t, (255, 255, 255), t, cv2.LINE_AA)
    return vis
