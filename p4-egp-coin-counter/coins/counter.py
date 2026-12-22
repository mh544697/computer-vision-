"""Count and value Egyptian coins in one overhead photo.

  photo -> find the reference card (ID-1, 85.6 x 54 mm) -> homography to a
  metric top-down view (fixes a tilted phone; now 1 mm = P px everywhere)
  -> white balance on the card -> Gaussian blur -> HoughCircles with the radius
  range implied by real coin sizes -> sub-pixel radius from radial edge
  profiles -> diameter in mm -> denomination by size (+ colour check) -> total.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .denominations import CURRENT, ID1_MM, Coin


@dataclass
class Detected:
    centre: np.ndarray       # in the photo (pixels)
    centre_mm: np.ndarray    # on the table, mm, top-down frame
    diameter_mm: float
    colour: str              # silver | gold | bimetal | ?
    b_centre: float          # Lab b* (yellowness) of centre and ring, after white balance
    b_ring: float
    coin: Coin | None        # None = unknown
    flag: str = ""           # why a coin needs a human look


@dataclass
class Result:
    coins: list
    total_egp: float
    counts: dict
    card: np.ndarray | None          # card corners in the photo
    px_per_mm: float
    H: np.ndarray | None             # photo -> top-down
    topdown: np.ndarray | None
    debug: dict = field(default_factory=dict)


@dataclass
class Config:
    rectify: bool = True             # homography from the card; off = single px/mm scale only
    use_colour: bool = True          # colour check (needed to separate same-size coins)
    size_sigma_mm: float = 0.45      # expected diameter measurement noise
    diameter_offset_mm: float = 0.0  # systematic bias, measured once with --calibrate
    max_size_err_mm: float = 1.3     # farther from every known diameter -> "unknown"
    gold_b: float = 14.0             # Lab b* above this counts as brass/gold
    hough_param1: int = 120          # Canny high threshold inside HoughCircles
    hough_param2: int = 22           # accumulator votes (lower = more, weaker circles)
    min_dist_frac: float = 0.85      # min centre distance as a fraction of the smallest coin diameter
    px_per_mm: float | None = None   # skip the card and use this fixed scale
    max_side: int = 2000             # larger photos are downscaled to this for processing
    card_mm: tuple = ID1_MM


# ---- 1. reference card --------------------------------------------------------
def _order(q):
    q = np.asarray(q, np.float64).reshape(4, 2)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def find_card(img, card_mm=ID1_MM, aspect_tol=0.3):
    """Largest convex quadrilateral whose side ratio roughly matches the card (85.6/54 = 1.59).

    The tolerance is wide on purpose: a tilted phone squeezes the card's
    apparent ratio anywhere between ~1.3 and ~1.9 (measured on the tilted test set)."""
    h, w = img.shape[:2]
    s = 1000 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g = cv2.morphologyEx(cv2.GaussianBlur(gray, (5, 5), 0), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # chroma (distance from neutral grey): a white/grey card on a coloured cloth of the
    # same brightness has almost no grey-level edge but a strong colour edge
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = cv2.normalize(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    chroma = cv2.morphologyEx(chroma, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    target = max(card_mm) / min(card_mm)
    best, best_score = None, 0
    for g, lo, hi in ((g, 40, 120), (g, 20, 60), (g, 60, 180), (chroma, 20, 60), (g, 10, 30)):
        e = cv2.dilate(cv2.Canny(g, lo, hi), np.ones((3, 3), np.uint8))
        e_wide = cv2.dilate(e, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:25]:
            area = cv2.contourArea(c)
            if not 0.01 * small.size / 3 < area < 0.5 * small.size / 3:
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
            # a card seen by a near-overhead phone keeps its opposite sides about equal (<= 1.17
            # even past the supported tilt); a strip of cloth edge or a fold does not
            if max(sides[0] / sides[2], sides[2] / sides[0], sides[1] / sides[3], sides[3] / sides[1]) > 1.35:
                continue
            fill = area / cv2.contourArea(q.astype(np.float32))
            # a card's outline fills its 4 corners (1.01-1.05 on the test sets); an oval, such as
            # a coin seen at an angle, bulges out of any 4-gon through it (1.2-1.5 on real photos)
            if fill > 1.15:
                continue
            # a real card has an edge along the whole of every side; the hull of a cluster
            # of coins only touches the coins at a few points
            sup = _side_support(e_wide, q)   # +-3 px: the hull sits on the outside of the edge line
            if sup < 0.65:
                continue
            score = area * fill * sup * (1 - abs(ratio - target) / target)
            if score > best_score:
                best, best_score = q / s, score
        if best is not None:
            break
    return best


def _side_support(edges, q, n=40):
    """Worst-side fraction of points along the quad's sides that lie on an edge pixel."""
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


def refine_card(img, q, band=6):
    """Sub-pixel card corners: fit a line to the strongest edge along each side."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        pts = []
        for t in np.linspace(0.15, 0.85, 40):  # skip rounded corners
            p0 = a + t * (b - a)
            offs = np.arange(-band, band + 0.5, 0.5)
            samp = p0 + offs[:, None] * n
            xs, ys = samp[:, 0].astype(np.float32), samp[:, 1].astype(np.float32)
            gxs = cv2.remap(gx, xs[None], ys[None], cv2.INTER_LINEAR)[0]
            gys = cv2.remap(gy, xs[None], ys[None], cv2.INTER_LINEAR)[0]
            mag = np.abs(gxs * n[0] + gys * n[1])
            k = int(np.argmax(mag))
            if 0 < k < len(mag) - 1:  # parabolic sub-sample peak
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


# ---- 2. metric top-down view --------------------------------------------------
def topdown_homography(img_shape, card, card_mm, ppm):
    """Homography photo -> top-down plane where the card is card_mm at ppm px/mm."""
    q = _order(card)
    long_first = np.linalg.norm(q[1] - q[0]) >= np.linalg.norm(q[3] - q[0])
    L, S = max(card_mm) * ppm, min(card_mm) * ppm
    w, h = (L, S) if long_first else (S, L)
    dst = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(q.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    ih, iw = img_shape[0], img_shape[1]
    corners = np.float64([[0, 0], [iw, 0], [iw, ih], [0, ih]])
    wz = (H @ np.c_[corners, np.ones(4)].T)[2]
    # keep the canvas to a window around the card: on a steeply tilted photo the far edge
    # stretches without limit (and past the horizon the corners are meaningless)
    R = 1.25 * max(iw, ih)
    cx, cy = w / 2, h / 2
    if np.all(wz > 1e-9):
        pc = cv2.perspectiveTransform(corners[None], H)[0]
        x0, x1 = max(pc[:, 0].min(), cx - R), min(pc[:, 0].max(), cx + R)
        y0, y1 = max(pc[:, 1].min(), cy - R), min(pc[:, 1].max(), cy + R)
    else:
        x0, x1, y0, y1 = cx - R, cx + R, cy - R, cy + R
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
    return T @ H, (int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0)))


def white_balance(img, card_mask):
    """Scale channels so the (white) card comes out neutral grey."""
    m = cv2.erode(card_mask, np.ones((15, 15), np.uint8)) > 0
    if m.sum() < 100:
        ref = img.reshape(-1, 3).mean(axis=0)  # grey-world fallback
    else:
        ref = np.median(img[m], axis=0)
    gains = ref.mean() / np.maximum(ref, 1)
    return cv2.merge([cv2.convertScaleAbs(c, alpha=float(g)) for c, g in zip(cv2.split(img), gains)])


# ---- 3. circles ---------------------------------------------------------------
def refine_radius(gray, c, r, n_rays=96, outer_frac=1.0):
    """Coin edge along each of n_rays rays, then a robust circle fit.

    On every ray the edge is the outermost gradient peak reaching `outer_frac`
    of that ray's strongest one (1.0 = the strongest edge). The strongest edge
    is the most repeatable (std ~0.2 mm on the test set) but it can sit on the
    rim just inside the true outline: that constant bias is what
    `--calibrate` measures and removes."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    rs = np.linspace(0.7 * r, 1.3 * r, 61)
    xs = (c[0] + np.outer(np.cos(ang), rs)).astype(np.float32)
    ys = (c[1] + np.outer(np.sin(ang), rs)).astype(np.float32)
    prof = cv2.remap(g, xs, ys, cv2.INTER_LINEAR)
    d = np.abs(np.diff(prof, axis=1))
    est = []
    for row in d:
        thr = outer_frac * row.max()
        peaks = np.flatnonzero((row[1:-1] >= thr) & (row[1:-1] >= row[:-2]) & (row[1:-1] >= row[2:])) + 1
        kk = int(peaks[-1]) if len(peaks) else int(np.argmax(row))
        if 0 < kk < len(row) - 1:
            den = row[kk - 1] - 2 * row[kk] + row[kk + 1]
            kk = kk + (0.5 * (row[kk - 1] - row[kk + 1]) / den if den != 0 else 0)
        est.append(np.interp(kk + 0.5, np.arange(len(rs)), rs))
    est = np.array(est)
    med = np.median(est)
    good = np.abs(est - med) < 0.06 * r  # drop rays that ran into a touching neighbour
    # also re-estimate the centre from the good edge points (least-squares circle fit)
    px = c[0] + np.cos(ang[good]) * est[good]
    py = c[1] + np.sin(ang[good]) * est[good]
    if good.sum() >= 12:
        A = np.c_[2 * px, 2 * py, np.ones(good.sum())]
        sol, *_ = np.linalg.lstsq(A, px ** 2 + py ** 2, rcond=None)
        cx, cy = sol[0], sol[1]
        rr = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
        if np.hypot(cx - c[0], cy - c[1]) < 0.15 * r and abs(rr - med) < 0.08 * r:
            return np.array([cx, cy]), float(rr)
    return np.asarray(c, float), float(med)


def measure_colour(lab, c, r):
    h, w = lab.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    x0, x1 = int(max(0, c[0] - r)), int(min(w, c[0] + r + 1))
    y0, y1 = int(max(0, c[1] - r)), int(min(h, c[1] + r + 1))
    rho = np.sqrt((xx[:, x0:x1] - c[0]) ** 2 + (yy[y0:y1] - c[1]) ** 2) / r
    sub = lab[y0:y1, x0:x1].astype(np.float32)
    centre = sub[rho < 0.42]
    ring = sub[(rho > 0.72) & (rho < 0.88)]
    b_c = float(np.median(centre[:, 2])) - 128 if len(centre) else 0.0
    b_r = float(np.median(ring[:, 2])) - 128 if len(ring) else 0.0
    return b_c, b_r


def colour_class(b_c, b_r, thr):
    gc, gr = b_c > thr, b_r > thr
    if gc and not gr and b_c - b_r > 0.6 * thr:
        return "bimetal"
    if gc and gr:
        return "gold"
    if not gc and not gr:
        return "silver"
    return "?"


def classify(d_mm, colour, spec, cfg: Config):
    """Pick the denomination with the best combined size + colour score."""
    best, best_cost = None, np.inf
    for coin in spec:
        size_err = abs(d_mm - coin.diameter_mm)
        if size_err > cfg.max_size_err_mm:
            continue
        cost = (size_err / cfg.size_sigma_mm) ** 2
        if cfg.use_colour and colour != "?":
            cost += 0 if colour == coin.colour else 9.0  # a colour mismatch costs like 3 sigma of size
        if not cfg.use_colour and coin.legacy:
            cost += 0.01  # same size and no colour: assume the current coin
        if cost < best_cost:
            best, best_cost = coin, cost
    flag = ""
    if best is None:
        flag = f"unknown size {d_mm:.1f} mm"
    elif cfg.use_colour and colour not in ("?", best.colour):
        flag = f"size says {best.label} but colour looks {colour}"
    elif cfg.use_colour and colour == "?":
        flag = "colour unclear"
    return best, flag


def count_coins(img, spec=None, cfg: Config | None = None) -> Result:
    """Count coins in a photo of any size (large photos are processed at cfg.max_side)."""
    if img is None or img.ndim != 3:
        raise RuntimeError("not a colour image")
    cfg = cfg or Config()
    side = max(img.shape[:2])
    if cfg.max_side and side > cfg.max_side:
        s = cfg.max_side / side
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        c2 = Config(**{**cfg.__dict__, "max_side": 0,
                       "px_per_mm": cfg.px_per_mm * s if cfg.px_per_mm else None})
        r = count_coins(small, spec, c2)
        S = np.diag([1 / s, 1 / s, 1.0])
        for d in r.coins:
            d.centre = d.centre / s
        r.card = None if r.card is None else r.card / s
        r.H = r.H @ np.linalg.inv(S)
        r.debug["processed_at"] = small.shape[1::-1]
        return r
    return _count(img, spec, cfg)


def _count(img, spec, cfg):
    spec = spec or CURRENT
    card = None if cfg.px_per_mm else find_card(img, cfg.card_mm)
    if card is not None:
        card = refine_card(img, card)
        long_px = 0.5 * (np.linalg.norm(card[1] - card[0]) + np.linalg.norm(card[2] - card[3]))
        short_px = 0.5 * (np.linalg.norm(card[3] - card[0]) + np.linalg.norm(card[2] - card[1]))
        if long_px < short_px:
            long_px, short_px = short_px, long_px
        ppm = 0.5 * (long_px / max(cfg.card_mm) + short_px / min(cfg.card_mm))
    elif cfg.px_per_mm:
        ppm = cfg.px_per_mm
    else:
        raise RuntimeError("reference card not found: put an ID/bank-sized card in the photo or pass --px-per-mm")

    if cfg.rectify and card is not None:
        H, size = topdown_homography(img.shape, card, cfg.card_mm, ppm)
        top = cv2.warpPerspective(img, H, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), H, size)
    else:
        H, top = np.eye(3), img.copy()
        valid = np.full(img.shape[:2], 255, np.uint8)
    card_mask = np.zeros(top.shape[:2], np.uint8)
    if card is not None:
        cq = cv2.perspectiveTransform(card[None].astype(np.float64), H)[0]
        cv2.fillPoly(card_mask, [cq.astype(np.int32)], 255)
    top_wb = white_balance(top, card_mask)
    gray = cv2.cvtColor(top_wb, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(top_wb, cv2.COLOR_BGR2LAB)

    dmin = min(c.diameter_mm for c in spec)
    dmax = max(c.diameter_mm for c in spec)
    rmin, rmax = int((dmin / 2 - 2.0) * ppm), int(np.ceil((dmax / 2 + 2.0) * ppm))
    blur = cv2.GaussianBlur(gray, (0, 0), max(1.0, 0.12 * ppm))
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.0, minDist=cfg.min_dist_frac * dmin * ppm,
                               param1=cfg.hough_param1, param2=cfg.hough_param2, minRadius=rmin, maxRadius=rmax)
    circles = [] if circles is None else circles.reshape(-1, 3)
    forbidden = cv2.dilate(card_mask, np.ones((int(3 * ppm), int(3 * ppm)), np.uint8)) | (255 - cv2.erode(valid, np.ones((5, 5), np.uint8)))
    Hinv = np.linalg.inv(H)
    found = []
    for x, y, r in circles:
        if forbidden[int(min(y, forbidden.shape[0] - 1)), int(min(x, forbidden.shape[1] - 1))]:
            continue
        c, rr = refine_radius(gray, (x, y), r)
        # reject duplicates (Hough can return a coin twice)
        if any(np.linalg.norm(c - f[0]) < 0.6 * min(rr, f[1]) for f in found):
            continue
        found.append((c, rr))
    out = []
    for c, rr in found:
        d_mm = 2 * rr / ppm - cfg.diameter_offset_mm
        b_c, b_r = measure_colour(lab, c, rr)
        col = colour_class(b_c, b_r, cfg.gold_b)
        coin, flag = classify(d_mm, col, spec, cfg)
        photo_c = cv2.perspectiveTransform(np.float64([[c]]), Hinv)[0, 0]
        out.append(Detected(photo_c, c / ppm, d_mm, col, b_c, b_r, coin, flag))
    counts = {}
    for d in out:
        k = d.coin.label if d.coin else "unknown"
        counts[k] = counts.get(k, 0) + 1
    total = round(sum(d.coin.value_egp for d in out if d.coin), 2)
    warning = ""
    if out and sum(1 for d in out if d.flag) > 0.3 * len(out):
        warning = ("many coins have unknown sizes or size/colour conflicts: the scale is probably wrong "
                   "(was the right rectangle taken as the card? see the magenta outline)")
    return Result(out, total, counts, card, ppm, H, top_wb,
                  debug={"radii_px": [f[1] for f in found], "warning": warning})
