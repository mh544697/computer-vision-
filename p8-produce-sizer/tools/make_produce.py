#!/usr/bin/env python3
"""Render phone photos of tomatoes or dates on a table next to an ID-1 card, with exact sizes.

  python tools/make_produce.py --kind tomato --n 40 --seed 1 --tilt 0 15 --out data/tomato_top
  python tools/make_produce.py --kind date   --n 40 --seed 2 --tilt 15 35 --out data/date_oblique
  python tools/make_produce.py --calib --out data/calib        # chessboard photos, same phone

Every fruit is a 3D ellipsoid resting on the table (tomatoes oblate, dates prolate on their
side), ray-cast with diffuse + specular shading, a calyx or wrinkles, and a soft shadow.
The phone (fixed intrinsics + barrel distortion) is held 30-48 cm above the table at the
given tilt from vertical, with a random azimuth and roll. Tables: white paper, wood,
blue cloth, slate, kraft paper. Light: warm, daylight or greenish fluorescent.

Ripeness stages
  tomato: green, turning, light_red, red        (a simplified USDA colour chart)
  date:   khalal, rutab, tamar                   (yellow-firm, half-soft, dark-dried)

truth/<name>.json: camera pose in the card's frame, the card's corners in the image, and per
fruit its semi-axes a, b, c (mm), stage, and its silhouette (bbox + RLE-free polygon) in the photo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from produce.geometry import Camera, ellipsoid_matrix  # noqa: E402

W, H = 1600, 1200
MARGIN = 120
CARD = (85.6, 54.0)
TEX_PPM = 3.0                     # table texture, px per mm
TEX_HALF = (330.0, 260.0)         # table region rendered, mm from the scene centre

STAGES = {
    "tomato": {"green": (70, 150, 95), "turning": (70, 165, 185), "light_red": (85, 110, 220), "red": (42, 48, 196)},
    "date": {"khalal": (55, 185, 228), "rutab": (40, 95, 160), "tamar": (28, 46, 88)},
}
SIZES = {"tomato": dict(width=(38, 100), hratio=(0.74, 0.92), elong=(1.0, 1.08)),
         "date": dict(length=(26, 58), wratio=(0.45, 0.62), hratio=(0.85, 1.0))}


def phone():
    return Camera(np.array([[1350.0, 0, 806.0], [0, 1350.0, 596.0], [0, 0, 1]]),
                  np.array([-0.10, 0.02, 0.0, 0.0, 0.0]), (W, H))


def look_at(eye, target, up):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ eye


# ---- table -----------------------------------------------------------------------------
def table_texture(rng, kind):
    tw, th = int(2 * TEX_HALF[0] * TEX_PPM), int(2 * TEX_HALF[1] * TEX_PPM)
    lo = cv2.resize(rng.normal(0, 1, (th // 60 + 2, tw // 60 + 2)).astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
    n = rng.normal(0, 1, (th, tw)).astype(np.float32)
    if kind == "paper":
        base, var = np.array([232, 234, 236.0]), 3 * n + 4 * lo
    elif kind == "kraft":
        base, var = np.array([120, 160, 190.0]), 6 * n + 6 * lo
    elif kind == "wood":
        y = np.arange(th, dtype=np.float32)[:, None]
        grain = np.sin(y / rng.uniform(5, 9) + 3 * lo + 0.6 * cv2.GaussianBlur(n, (0, 0), 6) * 8)
        base, var = np.array([70, 115, 165.0]), 14 * grain + 5 * n
    elif kind == "cloth":
        weave = (np.sin(np.arange(tw)[None, :] * 1.9) + np.sin(np.arange(th)[:, None] * 1.9)).astype(np.float32)
        base, var = np.array([150, 105, 60.0]), 6 * weave + 5 * n + 6 * lo
    else:  # slate
        base, var = np.array([62, 64, 66.0]), 5 * n + 6 * lo
    return np.clip(base[None, None, :] + var[..., None], 0, 255).astype(np.float32)


def draw_card(tex, rng, centre, angle):
    """White ID-1 card with print, drawn into the table texture. Returns its 4 corners (mm, scene)."""
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-np.sin(angle), np.cos(angle)])
    c = np.asarray(centre, float)
    corners = np.array([c - u * CARD[0] / 2 - v * CARD[1] / 2, c + u * CARD[0] / 2 - v * CARD[1] / 2,
                        c + u * CARD[0] / 2 + v * CARD[1] / 2, c - u * CARD[0] / 2 + v * CARD[1] / 2])

    def T(p):
        return np.round(((np.asarray(p) + TEX_HALF) * TEX_PPM) * 16).astype(np.int32)
    cv2.fillConvexPoly(tex, T(corners), (236, 238, 240), cv2.LINE_AA, 4)
    stripe = np.array([corners[0] + v * 8, corners[1] + v * 8, corners[1] + v * 15, corners[0] + v * 15])
    cv2.fillConvexPoly(tex, T(stripe), tuple(float(x) for x in rng.uniform(80, 170, 3)), cv2.LINE_AA, 4)
    for k in range(4):
        p0 = corners[0] + u * 10 + v * (24 + 6 * k)
        cv2.line(tex, tuple(T(p0) // 16), tuple(T(p0 + u * rng.uniform(25, 55)) // 16), (90, 90, 90), 2, cv2.LINE_AA)
    return corners


MARKER_MM, SLIP_MM = 40.0, 56.0


def draw_marker(tex, rng, centre, angle, marker_id=7):
    """Printed ArUco marker (DICT_4X4_50) on a white paper slip. Returns the marker's 4 corners
    (mm, scene) in ArUco order: top-left, top-right, bottom-right, bottom-left of the marker."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # the texture's y axis runs opposite to the table's Y seen from above: flip so it reads right
    mk = cv2.flip(cv2.aruco.generateImageMarker(d, marker_id, 240), 0).astype(np.float32)
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-np.sin(angle), np.cos(angle)])
    c = np.asarray(centre, float)

    def sq(size):
        return np.array([c - u * size / 2 - v * size / 2, c + u * size / 2 - v * size / 2,
                         c + u * size / 2 + v * size / 2, c - u * size / 2 + v * size / 2])
    slip = sq(SLIP_MM)
    T = lambda p: (np.asarray(p) + TEX_HALF) * TEX_PPM  # noqa: E731
    cv2.fillConvexPoly(tex, np.round(T(slip) * 16).astype(np.int32), (244, 245, 246), cv2.LINE_AA, 4)
    corners = sq(MARKER_MM)
    A = cv2.getAffineTransform(np.float32([[0, 0], [240, 0], [240, 240]]), np.float32(T(corners[:3])))
    warped = cv2.warpAffine(cv2.merge([mk, mk, mk]), A, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(np.ones((240, 240), np.float32), A, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_LINEAR)
    tex[:] = tex * (1 - m[..., None]) + np.minimum(warped, 244) * m[..., None]
    return corners, slip


# ---- fruit -------------------------------------------------------------------------------
def make_fruit(rng, kind):
    s = SIZES[kind]
    if kind == "tomato":
        w = rng.uniform(*s["width"])
        a, b = w / 2 * rng.uniform(*s["elong"]), w / 2
        c = b * rng.uniform(*s["hratio"])
    else:
        L = rng.uniform(*s["length"])
        a = L / 2
        b = a * rng.uniform(*s["wratio"])
        c = b * rng.uniform(*s["hratio"])
    stage = list(STAGES[kind])[rng.integers(len(STAGES[kind]))]
    col = np.array(STAGES[kind][stage], float) * rng.uniform(0.9, 1.1, 3)
    return {"kind": kind, "stage": stage, "a": float(a), "b": float(b), "c": float(c), "yaw": float(rng.uniform(0, np.pi)),
            "albedo": col.tolist(), "seed": int(rng.integers(1 << 30))}


def shade_fruit(f, X, n, view, light, ambient, kind):
    """Colour of surface points X (N, 3) with normals n, local coordinates for the pattern."""
    rng = np.random.default_rng(f["seed"])
    a, c, yaw = f["a"], f["c"], f["yaw"]
    cz, sz = np.cos(yaw), np.sin(yaw)
    loc = X - np.array([f["x"], f["y"], c])
    lx = (loc[:, 0] * cz + loc[:, 1] * sz) / a           # along the length, -1..1
    lz = loc[:, 2] / c                                    # -1 bottom .. 1 top
    alb = np.tile(np.array(f["albedo"]), (len(X), 1))
    if kind == "tomato":
        if f["stage"] in ("turning", "light_red"):        # blush from the blossom end (bottom)
            red = np.array(STAGES["tomato"]["red"], float)
            t = np.clip(0.5 - 0.6 * lz, 0, 1)[:, None]
            alb = alb * (1 - 0.5 * t) + red * 0.5 * t
        top = (lz > 0.93)                                 # calyx
        alb[top] = (40, 95, 50)
    else:
        if f["stage"] == "rutab":                         # brown from the tip, yellow at the stem end
            t = np.clip(0.5 + 0.7 * lx * rng.choice([-1, 1]), 0, 1)[:, None]
            alb = alb * (1 - t) + np.array(STAGES["date"]["khalal"], float) * t * 0.85 + alb * 0.15 * t
        if f["stage"] == "tamar":                         # wrinkles: perturb the normals
            ph = rng.uniform(0, 6.28, 3)
            bump = 0.25 * np.sin(18 * lx + ph[0]) * np.sin(9 * lz + ph[1])
            n = n + bump[:, None] * np.array([np.sin(ph[2]), np.cos(ph[2]), 0.3])
            n /= np.linalg.norm(n, axis=1, keepdims=True)
    diff = np.clip(n @ light, 0, 1)
    col = alb * (ambient + (1 - ambient) * diff[:, None])
    if kind == "tomato" or f["stage"] == "khalal":       # glossy skin
        hv = light[None, :] + view
        hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        spec = np.clip(np.sum(n * hv, axis=1), 0, 1) ** (90 if kind == "tomato" else 25)
        col += (190 if kind == "tomato" else 80) * spec[:, None]
    return col


def raycast(fruits, Rm, t, Kc, cw, ch, light, ambient, ss=2):
    """Ray-cast the fruit into a canvas at ss x ss supersampling with a z-buffer.
    Returns colour (ch, cw, 3), coverage alpha (ch, cw) and the fruit id per pixel (-1 = none)."""
    Ki = np.linalg.inv(Kc)
    C = -Rm.T @ t
    big = np.zeros((ch * ss, cw * ss, 3), np.float32)
    zbuf = np.full((ch * ss, cw * ss), np.inf, np.float32)
    owner = np.full((ch * ss, cw * ss), -1, np.int16)
    for k, f in enumerate(fruits):
        a, b, c = f["a"], f["b"], f["c"]
        r = max(a, b, c)
        box = np.array([[f["x"] + dx * r, f["y"] + dy * r, c + dz * c] for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
        q = (Kc @ (Rm @ box.T + t[:, None])).T
        q = q[:, :2] / q[:, 2:]
        x0, y0 = np.floor(q.min(0)).astype(int) - 2
        x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cw), min(y1, ch)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = (np.arange(x0 * ss, x1 * ss) + 0.5) / ss - 0.5
        ys = (np.arange(y0 * ss, y1 * ss) + 0.5) / ss - 0.5
        U, V = np.meshgrid(xs, ys)
        d = (Rm.T @ (Ki @ np.vstack([U.ravel(), V.ravel(), np.ones(U.size)]))).T
        M = ellipsoid_matrix(a, b, c, f["yaw"])
        X0 = np.array([f["x"], f["y"], c])
        dm = d @ M
        A = np.sum(dm * d, axis=1)
        B = 2 * dm @ (C - X0)
        Cc = (C - X0) @ M @ (C - X0) - 1
        disc = B * B - 4 * A * Cc
        s = np.full(len(d), np.inf)
        hit = disc >= 0
        s[hit] = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
        s[s <= 0] = np.inf
        sl = (slice(y0 * ss, y1 * ss), slice(x0 * ss, x1 * ss))
        zs = zbuf[sl].ravel()
        win = np.flatnonzero(s < zs)
        if len(win) == 0:
            continue
        Xh = C + s[win, None] * d[win]
        n = (Xh - X0) @ M
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        view = -d[win] / np.linalg.norm(d[win], axis=1, keepdims=True)
        cc = shade_fruit(f, Xh, n, view, light, ambient, f["kind"])
        zs[win] = s[win]
        zbuf[sl] = zs.reshape(U.shape)
        blk = big[sl].reshape(-1, 3)
        blk[win] = cc
        big[sl] = blk.reshape(U.shape[0], U.shape[1], 3)
        ob = owner[sl].ravel()
        ob[win] = k
        owner[sl] = ob.reshape(U.shape)
    col = cv2.resize(big, (cw, ch), interpolation=cv2.INTER_AREA)
    has = (owner >= 0).astype(np.float32)
    alpha = cv2.resize(has, (cw, ch), interpolation=cv2.INTER_AREA)
    col = np.where(alpha[..., None] > 0, col / np.maximum(alpha[..., None], 1e-6), 0)
    ids = np.full((ch, cw), -1, np.int32)
    best = np.zeros((ch, cw), np.float32)
    for k in range(len(fruits)):
        cov = cv2.resize((owner == k).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
        better = (cov >= 0.5) & (cov > best)
        ids[better] = k
        best = np.maximum(best, cov)
    return col, alpha, ids


def distortion_maps(cam):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.c_[xx.ravel(), yy.ravel()].reshape(-1, 1, 2)
    Kc = cam.K.copy()
    Kc[0, 2] += MARGIN
    Kc[1, 2] += MARGIN
    und = cv2.undistortPoints(pts, cam.K, cam.dist, R=None, P=Kc,
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-4)).reshape(H, W, 2)
    return und[..., 0].copy(), und[..., 1].copy(), Kc


def render_photo(rng, cam, maps, kind, n_fruit, tilt, reference="card", table=None):
    mx, my, Kc = maps
    cw, ch = W + 2 * MARGIN, H + 2 * MARGIN
    table = table or ["paper", "wood", "cloth", "slate", "kraft"][rng.integers(5)]
    tex = table_texture(rng, table)
    # layout in the scene frame (mm): card somewhere, fruit around the centre, footprints apart
    fruits, foot = [], []
    card_c = rng.uniform([-120, -90], [120, 90])
    card_ang = rng.uniform(0, np.pi)
    foot.append((card_c, 55.0))
    tries = 0
    while len(fruits) < n_fruit and tries < 4000:
        tries += 1
        f = make_fruit(rng, kind)
        p = rng.uniform([-140, -105], [140, 105])
        r = max(f["a"], f["b"])
        touch = rng.random() < 0.25                       # some fruit touch a neighbour
        ok = all(np.linalg.norm(p - q) > rr + r + (0.0 if (touch and rr < 54) else 8.0) for q, rr in foot)
        if ok and all(np.linalg.norm(p - q) > 0.92 * (rr + r) for q, rr in foot[1:]):
            f["x"], f["y"] = float(p[0]), float(p[1])
            fruits.append(f)
            foot.append((p, r))
    if reference == "aruco":
        corners, _ = draw_marker(tex, rng, card_c, card_ang)
    else:
        corners = draw_card(tex, rng, card_c, card_ang)
    # light and shadows (drawn on the table, offset away from the light)
    el, az = np.radians(rng.uniform(45, 80)), rng.uniform(0, 2 * np.pi)
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    sh = np.zeros(tex.shape[:2], np.float32)
    for f in fruits:
        off = -light[:2] / max(light[2], 0.3) * f["c"]
        cx, cy = (np.array([f["x"], f["y"]]) + off + TEX_HALF) * TEX_PPM
        cv2.ellipse(sh, (int(cx), int(cy)), (int(f["a"] * TEX_PPM * 0.95), int(f["b"] * TEX_PPM * 0.95)),
                    np.degrees(f["yaw"]), 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 5 * TEX_PPM)
    tex *= (1 - 0.45 * np.clip(sh, 0, 1))[..., None]
    # camera: re-pick until the whole card is in the frame (the user is told to keep it in view)
    for _ in range(200):
        th_ = np.radians(rng.uniform(*tilt))
        phi = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(300, 480)
        target = np.array([rng.uniform(-15, 15), rng.uniform(-15, 15), 0.0])
        eye = target + dist * np.array([np.sin(th_) * np.cos(phi), np.sin(th_) * np.sin(phi), np.cos(th_)])
        roll = rng.uniform(0, 2 * np.pi)
        up = np.array([np.cos(roll), np.sin(roll), 0.0])
        if th_ > np.radians(5):                           # tilted: keep the horizon roughly level
            up = np.array([np.cos(phi), np.sin(phi), 0.0]) * -1 + 0.2 * up
        Rm, t = look_at(eye, target, up)
        cc, _ = cv2.projectPoints(np.c_[corners, np.zeros(4)].reshape(-1, 1, 3), cv2.Rodrigues(Rm)[0], t, cam.K, cam.dist)
        cc = cc.reshape(-1, 2)
        if cc.min() > 25 and cc[:, 0].max() < W - 25 and cc[:, 1].max() < H - 25:
            break
    A = np.array([[1 / TEX_PPM, 0, -TEX_HALF[0]], [0, 1 / TEX_PPM, -TEX_HALF[1]], [0, 0, 1]])
    Hg = Kc @ np.c_[Rm[:, :2], t] @ A
    img = cv2.warpPerspective(tex, Hg, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    gain = rng.uniform(0.85, 1.1)
    img *= gain * (0.55 + 0.45 * light[2])
    ambient = rng.uniform(0.3, 0.45)
    col, alpha, ids = raycast(fruits, Rm, t, Kc, cw, ch, light, ambient)
    img = img * (1 - alpha[..., None]) + col * gain * alpha[..., None]
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ids_d = cv2.remap(ids.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    illum = {"warm": (0.78, 0.95, 1.18), "daylight": (1.0, 1.0, 1.0), "fluorescent": (1.04, 1.1, 0.9),
             "shade": (1.12, 1.0, 0.86)}
    ill = list(illum)[rng.integers(len(illum))]
    out = out * np.array(illum[ill], np.float32)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.1)) + rng.normal(0, rng.uniform(1.5, 4), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 95))])
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    # truth in the reference's frame
    c0 = corners[0]
    u = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
    v = np.array([-u[1], u[0]])
    Rc = np.array([[u[0], v[0], 0], [u[1], v[1], 0], [0, 0, 1.0]])
    Rcam = Rm @ Rc
    tcam = Rm @ np.array([c0[0], c0[1], 0.0]) + t
    rvec, _ = cv2.Rodrigues(Rcam)
    card_img, _ = cv2.projectPoints(np.c_[corners, np.zeros(4)].reshape(-1, 1, 3), cv2.Rodrigues(Rm)[0], t, cam.K, cam.dist)
    items = []
    for k, f in enumerate(fruits):
        m = (ids_d == k).astype(np.uint8)
        if m.sum() < 30:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        x, y, w_, h_ = cv2.boundingRect(cnt)
        cut = x <= 1 or y <= 1 or x + w_ >= W - 1 or y + h_ >= H - 1
        p = np.array([f["x"], f["y"]]) - c0
        items.append({"kind": kind, "stage": f["stage"], "a": round(f["a"], 3), "b": round(f["b"], 3), "c": round(f["c"], 3),
                      "length_mm": round(2 * max(f["a"], f["b"]), 2), "width_mm": round(2 * min(f["a"], f["b"]), 2),
                      "height_mm": round(2 * f["c"], 2), "x_card": round(float(p @ u), 2), "y_card": round(float(p @ v), 2),
                      "mask_area": int(m.sum()), "bbox": [x, y, w_, h_], "centroid": [float(np.mean(np.nonzero(m)[1])),
                                                                                    float(np.mean(np.nonzero(m)[0]))],
                      "contour": cnt.reshape(-1, 2)[:: max(1, len(cnt) // 120)].tolist(), "cut_by_frame": bool(cut)})
    truth = {"kind": kind, "table": table, "illuminant": ill, "tilt_deg": float(np.degrees(th_)), "reference": reference,
             "marker_mm": MARKER_MM if reference == "aruco" else None,
             "rvec": rvec.ravel().tolist(), "tvec": tcam.ravel().tolist(),
             "card_corners_image": card_img.reshape(-1, 2).round(2).tolist(), "items": items}
    return out, truth, ids_d


def chessboard_photos(cam, rng, out, n=15, cols=9, rows=6, sq=0.025):
    out.mkdir(parents=True, exist_ok=True)
    ppm = 2400
    bw, bh = int((cols + 3) * sq * ppm), int((rows + 3) * sq * ppm)
    board = np.full((bh, bw), 245, np.uint8)
    for i in range(rows + 1):
        for j in range(cols + 1):
            if (i + j) % 2 == 0:
                x0, y0 = int((1 + j) * sq * ppm), int((1 + i) * sq * ppm)
                board[y0:y0 + int(sq * ppm), x0:x0 + int(sq * ppm)] = 25
    board = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR).astype(np.float32)
    mx, my, Kc = distortion_maps(cam)
    k = 0
    while k < n:
        rv = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.6)])
        Rb, _ = cv2.Rodrigues(rv)
        z = rng.uniform(0.5, 0.8)
        # board towards each corner of the frame in turn (half field of view is ~0.59 z by 0.44 z)
        cx, cy = [(-0.26, -0.17), (0.26, -0.17), (0.26, 0.17), (-0.26, 0.17), (0, 0)][k % 5]
        tb = np.array([(cx + rng.uniform(-0.1, 0.1)) * z, (cy + rng.uniform(-0.08, 0.08)) * z, z]) \
            - Rb @ np.array([bw / ppm / 2, bh / ppm / 2, 0])
        Hb = Kc @ np.c_[Rb[:, :2], tb] @ np.array([[1 / ppm, 0, 0], [0, 1 / ppm, 0], [0, 0, 1]])
        bg = np.zeros((H + 2 * MARGIN, W + 2 * MARGIN, 3), np.float32) + rng.uniform(90, 170, 3)
        warped = cv2.warpPerspective(board, Hb, (bg.shape[1], bg.shape[0]))
        mask = cv2.warpPerspective(np.ones(board.shape[:2], np.float32), Hb, (bg.shape[1], bg.shape[0]))[..., None]
        img = cv2.remap(warped * mask + bg * (1 - mask), mx, my, cv2.INTER_LINEAR)
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        ok, c = cv2.findChessboardCorners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (cols, rows))
        if ok and c.reshape(-1, 2).min() > 8 and c[..., 0].max() < W - 8 and c[..., 1].max() < H - 8:
            cv2.imwrite(str(out / f"calib_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            k += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["tomato", "date"], default="tomato")
    ap.add_argument("--n", type=int, default=30, help="photos")
    ap.add_argument("--fruit", type=int, nargs=2, default=[4, 11], help="min max fruit per photo")
    ap.add_argument("--tilt", type=float, nargs=2, default=[0, 15], help="camera tilt from vertical, degrees")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calib", action="store_true", help="write chessboard photos instead")
    ap.add_argument("--reference", choices=["card", "aruco"], default="card", help="ID-1 card or a printed 40 mm ArUco")
    ap.add_argument("--table", choices=["paper", "wood", "cloth", "slate", "kraft"], help="always this table")
    ap.add_argument("--out", type=Path, default=Path("data/produce"))
    a = ap.parse_args(argv)
    cam = phone()
    rng = np.random.default_rng(a.seed)
    if a.calib:
        chessboard_photos(cam, rng, a.out)
        cam.save(a.out / "camera_true.json")
        print(f"chessboard photos -> {a.out}")
        return
    (a.out / "photos").mkdir(parents=True, exist_ok=True)
    (a.out / "truth").mkdir(parents=True, exist_ok=True)
    maps = distortion_maps(cam)
    n_items = 0
    for i in range(a.n):
        img, truth, _ = render_photo(rng, cam, maps, a.kind, int(rng.integers(a.fruit[0], a.fruit[1] + 1)), a.tilt,
                                     a.reference, a.table)
        cv2.imwrite(str(a.out / "photos" / f"{a.kind}_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (a.out / "truth" / f"{a.kind}_{i:03d}.json").write_text(json.dumps(truth))
        n_items += len(truth["items"])
    cam.save(a.out / "camera_true.json")
    print(f"{a.n} photos, {n_items} {a.kind}es -> {a.out}" if a.kind == "tomato" else f"{a.n} photos, {n_items} dates -> {a.out}")


if __name__ == "__main__":
    main()
