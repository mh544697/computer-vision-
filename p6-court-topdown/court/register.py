"""Find the court in one photo: floor -> white-line pixels -> Hough lines ->
two line families (along / across the court) -> line-to-template hypotheses
(4 lines -> 4 corners -> homography, thousands at once) -> best homography by
template-to-image agreement -> least-squares refinement.

The homography H maps court metres (template) to image pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from .templates import Court


@dataclass
class Fit:
    H: np.ndarray                 # court (m) -> image (px)
    score: float                  # F-score of projected template vs detected line pixels (0..1)
    inlier_px: float              # RMS distance of those points to the nearest line pixel
    lines: list                   # detected image lines (rho, theta, support)
    families: tuple               # indices of the line families (across, along the court)
    n_hypotheses: int
    debug: dict = field(default_factory=dict)


# ---- 1. line pixels ----------------------------------------------------------------
def floor_mask_colour(img):
    """Largest region with the colour of the floor seen at the bottom-centre of the
    photo, minus busy texture (a crowd of similar average colour); holes filled."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[int(0.6 * h):int(0.95 * h), int(0.3 * w):int(0.7 * w)].reshape(-1, 3), axis=0)
    d = np.sqrt((((lab - ref) * [0.5, 1, 1]) ** 2).sum(axis=2))
    m = (d < max(18.0, np.percentile(d, 30) * 1.6)).astype(np.uint8) * 255
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    smooth_ref = np.median(sd[int(0.6 * h):int(0.95 * h), int(0.3 * w):int(0.7 * w)])
    m &= (sd < max(6.0, 3 * smooth_ref)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.full((h, w), 255, np.uint8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (cc == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros((h, w), np.uint8)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return cv2.dilate(out, np.ones((9, 9), np.uint8))


def floor_mask_texture(img):
    """The playing surface: the large smooth region at the bottom of the photo.

    Colour alone fails when the court and its run-off area are painted
    differently; texture does not (stands and crowds are busy, floors are
    smooth). Holes from lines and players are filled."""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0))
    smooth_ref = np.median(sd[int(0.55 * h):int(0.95 * h), int(0.2 * w):int(0.8 * w)])
    m = (sd < max(6.0, 3 * smooth_ref)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.full((h, w), 255, np.uint8)
    # the floor reaches the lower part of the photo: largest such component
    low = cc[int(0.75 * h):, :]
    cand = [k for k in range(1, n) if (low == k).any()] or list(range(1, n))
    big = max(cand, key=lambda k: stats[k, cv2.CC_STAT_AREA])
    region = (cc == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros((h, w), np.uint8)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return cv2.dilate(out, np.ones((9, 9), np.uint8))


def floor_mask(img, kind="colour"):
    return {"colour": floor_mask_colour, "texture": floor_mask_texture}[kind](img)


def line_mask(img, floor=None, tophat_px=13, thresh=14, low=7, max_sat=95):
    """Thin, bright, unsaturated structures on the floor = painted white lines.

    A white top-hat keeps what is brighter than its surroundings and narrower
    than `tophat_px`: lines survive, glare blobs and white shirts mostly do not."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[:, :, 2], (3, 3), 0)
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tophat_px, tophat_px)))
    S = hsv[:, :, 1].astype(np.int16)
    # white paint is unsaturated; a far line only 1 px wide mixes with the floor
    # colour, so also accept pixels clearly *less* saturated than the floor itself
    sat_ok = S < max_sat
    if floor is not None and floor.any():
        s_floor = int(np.median(S[floor > 0]))
        sat_ok |= S < s_floor - 12
    # hysteresis (as in Canny): weak line pixels count if connected to strong ones,
    # which keeps faint far lines whole instead of dotted
    weak = ((th > low) & sat_ok).astype(np.uint8) * 255
    if floor is not None:
        weak &= floor
    strong = (th > thresh) & (weak > 0)
    n, cc, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(cc[strong])] = True
    keep[0] = False
    m = keep[cc].astype(np.uint8) * 255
    # no morphological opening: far lines are only 1 px wide and would be erased
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < 12  # drop isolated specks (texture, noise)
    small[0] = False
    m[small[cc]] = 0
    return m


# ---- 2. lines ------------------------------------------------------------------------
def hough_lines(mask, max_lines=14):
    """HoughLinesP segments merged into infinite lines (rho, theta) with support in px."""
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, 30, minLineLength=30, maxLineGap=25)
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(np.float64)
    groups = []  # each: list of (x1,y1,x2,y2)
    for s in sorted(segs, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        x1, y1, x2, y2 = s
        th = np.arctan2(x1 - x2, y2 - y1) % np.pi  # normal angle
        rho = x1 * np.cos(th) + y1 * np.sin(th)
        for g in groups:
            dth = abs((th - g["th"] + np.pi / 2) % np.pi - np.pi / 2)
            # distance of this segment's endpoints to the group's line
            d = max(abs(x1 * np.cos(g["th"]) + y1 * np.sin(g["th"]) - g["rho"]),
                    abs(x2 * np.cos(g["th"]) + y2 * np.sin(g["th"]) - g["rho"]))
            if dth < np.radians(2.5) and d < 6:
                g["segs"].append(s)
                break
        else:
            groups.append({"th": th, "rho": rho, "segs": [s]})
    lines = []
    for g in groups:
        S = np.array(g["segs"])
        L = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
        if L.sum() < 60:
            continue
        pts = np.r_[S[:, :2], S[:, 2:]]
        wts = np.r_[L, L]
        c = (pts * wts[:, None]).sum(0) / wts.sum()
        cov = ((pts - c).T * wts) @ (pts - c) / wts.sum()
        evals, evecs = np.linalg.eigh(cov)
        dvec = evecs[:, 1]
        nvec = np.array([-dvec[1], dvec[0]])
        th = np.arctan2(nvec[1], nvec[0])
        rho = c @ nvec
        if rho < 0:
            th, rho = th + np.pi, -rho
        lines.append((rho, th % (2 * np.pi), L.sum(), pts.min(axis=0), pts.max(axis=0)))
    lines.sort(key=lambda l: -l[2])
    # non-maximum suppression: a thick painted line gives two parallel edges,
    # and a long line is often split; keep the strongest, absorb the rest
    kept = []
    for rho, th, sup, lo, hi in lines:
        n = np.array([np.cos(th), np.sin(th)])
        dup = False
        for k, (r2, t2, s2, lo2, hi2) in enumerate(kept):
            n2 = np.array([np.cos(t2), np.sin(t2)])
            if abs(n @ n2) < np.cos(np.radians(3)):
                continue
            # distance of this line's extreme points to the kept line
            ends = np.array([lo, hi, (lo + hi) / 2])
            if np.max(np.abs(ends @ n2 - r2)) < 12:
                kept[k] = (r2, t2, s2 + sup, np.minimum(lo, lo2), np.maximum(hi, hi2))
                dup = True
                break
        if not dup:
            kept.append((rho, th, sup, lo, hi))
    kept.sort(key=lambda l: -l[2])
    return [(r, t, s_, (lo + hi) / 2) for r, t, s_, lo, hi in kept[:max_lines]]


def _homog(line):
    rho, th = line[0], line[1]
    return np.array([np.cos(th), np.sin(th), -rho])


# ---- 3. hypotheses -----------------------------------------------------------------
def _order_family(lines, fam, img_shape):
    """Sort lines of one family by where they cross a reference line through the
    image centre, perpendicular to the family's mean direction."""
    h, w = img_shape[:2]
    c = np.array([w / 2, h / 2])
    ths = np.array([lines[k][1] for k in fam])
    mean_n = np.array([np.cos(ths).mean(), np.sin(ths).mean()])
    # signed distance of each line from the centre along the mean normal
    keys = []
    for k in fam:
        rho, th = lines[k][0], lines[k][1]
        nrm = np.array([np.cos(th), np.sin(th)])
        s = 1 if nrm @ mean_n >= 0 else -1
        keys.append(s * (rho - c @ nrm))
    return [fam[i] for i in np.argsort(keys)]


def _batch_homography(src, dst):
    """Solve many 4-point homographies at once. src, dst: (N, 4, 2)."""
    N = src.shape[0]
    A = np.zeros((N, 8, 8))
    b = np.zeros((N, 8))
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    A[:, 0::2, 0], A[:, 0::2, 1], A[:, 0::2, 2] = x, y, 1
    A[:, 0::2, 6], A[:, 0::2, 7] = -u * x, -u * y
    A[:, 1::2, 3], A[:, 1::2, 4], A[:, 1::2, 5] = x, y, 1
    A[:, 1::2, 6], A[:, 1::2, 7] = -v * x, -v * y
    b[:, 0::2], b[:, 1::2] = u, v
    ok = np.abs(np.linalg.det(A)) > 1e-9
    h = np.zeros((N, 8))
    h[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    H = np.concatenate([h, np.ones((N, 1))], axis=1).reshape(N, 3, 3)
    return H, ok


def _score_many(Hs, pts, dt, sigma=3.0, miss_penalty=0.25):
    """Evidence for each homography: every visible template point near a line pixel
    adds up to 1; one that lands far from any line costs `miss_penalty` (a little,
    since players hide parts of the lines)."""
    h, w = dt.shape
    P = np.einsum("nij,pj->npi", Hs, np.c_[pts, np.ones(len(pts))])
    z = P[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = P[..., 0] / z, P[..., 1] / z
    vis = (z > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    ui = np.clip(np.nan_to_num(u), 0, w - 1).astype(int)
    vi = np.clip(np.nan_to_num(v), 0, h - 1).astype(int)
    d = dt[vi, ui]
    s = np.where(vis, np.exp(-(d / sigma) ** 2) - miss_penalty * (d > 4 * sigma), 0).sum(axis=1)
    return s, vis.sum(axis=1)


def _plausible(H, court, img_shape):
    """Court corners must project to a convex, non-mirrored quad, near side at the bottom."""
    L, W = court.length / 2, court.width / 2
    corners = np.array([[-L, -W, 1], [L, -W, 1], [L, W, 1], [-L, W, 1]]) @ H.T
    if np.any(corners[:, 2] <= 0):
        # part of the court is behind the camera: only allow if the near side is in front
        return False
    q = corners[:, :2] / corners[:, 2:]
    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    cross = [cross2(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]) for i in range(4)]
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        return False
    if cross[0] < 0:  # mirrored
        return False
    far_y = (q[0, 1] + q[1, 1]) / 2
    near_y = (q[2, 1] + q[3, 1]) / 2
    if near_y <= far_y:
        return False
    # not collapsed: the projected court must cover a real area of the photo
    h, w = img_shape[:2]
    area = 0.5 * abs(sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4)))
    if area < 0.05 * w * h:
        return False
    # and a 1 m step on the court must not shrink to nothing anywhere in view
    c = np.array([0.0, 0.0, 1.0]) @ H.T
    return c[2] > 0


def register(img, court: Court, max_lines=14, top_k=120, refine=True, debug=False, good_enough=0.6) -> Fit | None:
    """Try the colour-based floor mask first; if the fit is not convincing, retry with
    the texture-based one (courts whose run-off area is painted differently) and keep
    the more confident result."""
    best = None
    for kind in ("colour", "texture"):
        fit = _register(img, court, floor_mask(img, kind), max_lines, top_k, refine, debug)
        if fit is not None:
            fit.debug["floor_kind"] = kind
            if best is None or fit.score > best.score:
                best = fit
        if best is not None and best.score >= good_enough:
            break
    return best


def _register(img, court, floor, max_lines, top_k, refine, debug):
    h, w = img.shape[:2]
    mask = line_mask(img, floor)
    lines = hough_lines(mask, max_lines)
    # Camera in the stands on the near side: lines along the court (touchlines,
    # sidelines, lane lines) look roughly horizontal, the rest cross them.
    horiz = [k for k, l in enumerate(lines) if abs(np.sin(l[1])) > np.sin(np.radians(55))]
    other = [k for k in range(len(lines)) if k not in horiz]
    fams = (other[:8], horiz[:7])
    if len(fams[0]) < 2 or len(fams[1]) < 2:
        return None
    dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    pts_full = court.sample(0.1)
    rng = np.random.default_rng(0)
    pts_sub = pts_full[rng.choice(len(pts_full), min(250, len(pts_full)), replace=False)]
    tx = [x for x, _ in court.x_lines()]
    ty = [y for y, _ in court.y_lines()]
    Lh = [_homog(l) for l in lines]

    hyps_src, hyps_dst = [], []
    for famX, famY in (fams,):
        ox = _order_family(lines, famX, img.shape)
        oy = _order_family(lines, famY, img.shape)
        for i1, i2 in combinations(range(len(ox)), 2):
            for j1, j2 in combinations(range(len(oy)), 2):
                ix = [np.cross(Lh[ox[a]], Lh[oy[b]]) for a in (i1, i2) for b in (j1, j2)]
                if any(abs(p[2]) < 1e-9 for p in ix):
                    continue
                img_pts = np.array([p[:2] / p[2] for p in ix])  # (a1,b1),(a1,b2),(a2,b1),(a2,b2)
                if np.abs(img_pts).max() > 20 * max(h, w):
                    continue
                dmin = min(np.linalg.norm(img_pts[a] - img_pts[b]) for a, b in combinations(range(4), 2))
                if dmin < 15:
                    continue
                for xa, xb in combinations(range(len(tx)), 2):
                    for ya, yb in combinations(range(len(ty)), 2):
                        for X1, X2 in ((tx[xa], tx[xb]), (tx[xb], tx[xa])):
                            for Y1, Y2 in ((ty[ya], ty[yb]), (ty[yb], ty[ya])):
                                hyps_src.append([[X1, Y1], [X1, Y2], [X2, Y1], [X2, Y2]])
                                hyps_dst.append(img_pts)
    if not hyps_src:
        return None
    src = np.array(hyps_src, float)
    dst = np.array(hyps_dst, float)
    best_scores, best_H = [], []
    for k in range(0, len(src), 8000):  # batches keep memory flat
        Hs, ok = _batch_homography(src[k:k + 8000], dst[k:k + 8000])
        s, _ = _score_many(Hs, pts_sub, dt)
        s[~ok] = -1
        top = np.argsort(-s)[:top_k * 3]
        best_scores += list(s[top])
        best_H += list(Hs[top])
    order = np.argsort(-np.array(best_scores))
    cands = []
    for k in order:
        H = best_H[k]
        if _plausible(H, court, img.shape):
            cands.append(H)
        if len(cands) >= top_k:
            break
    if not cands:
        return None
    # re-rank the shortlist by a two-way agreement score (catches homographies that
    # pile many template points onto a few strong lines)
    fs = [f_score(Hc, court, mask) for Hc in cands]
    H = cands[int(np.argmax(fs))]
    if refine:
        H = refine_homography(H, pts_full, dt)
    s, vis = _score_many(H[None], pts_full, dt)
    P = np.c_[pts_full, np.ones(len(pts_full))] @ H.T
    uv = P[:, :2] / P[:, 2:3]
    inside = (P[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    d = dt[uv[inside, 1].astype(int), uv[inside, 0].astype(int)]
    rms = float(np.sqrt(np.mean(np.minimum(d, 10) ** 2))) if len(d) else np.inf
    fit = Fit(H, f_score(H, court, mask), rms, lines, fams, len(src))
    if debug:
        fit.debug = {"mask": mask, "floor": floor}
    return fit


def draw_template(H, court, shape, thickness=1, step=0.05):
    """Rasterise the court lines as seen through H (only the part in front of the camera)."""
    h, w = shape[:2]
    canvas = np.zeros((h, w), np.uint8)
    polys = []
    for x1, y1, x2, y2 in court.segments:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / 0.5))
        t = np.linspace(0, 1, n)
        polys.append(np.c_[x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
    for cx, cy, r, a0, a1 in court.arcs:
        a = np.radians(np.linspace(a0, a1, max(8, int(abs(a1 - a0) / 3))))
        polys.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
    for P in polys:
        q = np.c_[P, np.ones(len(P))] @ H.T
        if np.any(q[:, 2] <= 1e-6):
            continue
        uv = q[:, :2] / q[:, 2:]
        if np.abs(uv).max() > 1e5:
            continue
        cv2.polylines(canvas, [np.round(uv * 4).astype(np.int32)], False, 255, thickness, cv2.LINE_8, shift=2)
    return canvas


def f_score(H, court, mask, tol=3):
    """Agreement between projected template and detected line pixels, both ways:
    precision = template pixels that land on lines, recall = line pixels explained."""
    T = draw_template(H, court, mask.shape)
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    nT, nM = (T > 0).sum(), (mask > 0).sum()
    if nT < 50 or nM == 0:
        return 0.0
    prec = (T & cv2.dilate(mask, k)).astype(bool).sum() / nT
    rec = (mask & cv2.dilate(T, k)).astype(bool).sum() / nM
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def refine_homography(H, pts, dt, iters=3):
    """Least squares on the distance transform: pull every visible template point
    onto the nearest line pixel (robust: far points are ignored)."""
    from scipy.optimize import least_squares
    h, w = dt.shape
    dtf = dt.astype(np.float32)

    def residuals(p, sel):
        Hp = np.r_[p, 1.0].reshape(3, 3)
        P = sel @ Hp.T
        u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
        d = cv2.remap(dtf, u.astype(np.float32)[None], v.astype(np.float32)[None], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=20)[0]
        return d

    Hn = H / H[2, 2]
    for _ in range(iters):
        P = np.c_[pts, np.ones(len(pts))] @ Hn.T
        u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
        ok = (P[:, 2] > 0) & (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        if ok.sum() < 30:
            return Hn
        d = dt[v[ok].astype(int), u[ok].astype(int)]
        sel = np.c_[pts, np.ones(len(pts))][ok][d < 6]
        if len(sel) < 30:
            return Hn
        r = least_squares(residuals, Hn.ravel()[:8], args=(sel,), loss="soft_l1", f_scale=1.5,
                          x_scale="jac", max_nfev=60)
        Hn = np.r_[r.x, 1.0].reshape(3, 3)
    return Hn
