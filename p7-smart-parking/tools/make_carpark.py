#!/usr/bin/env python3
"""Render a synthetic day at a car park, seen by one fixed, slightly distorted camera.

  python tools/make_carpark.py --seed 1 --out data/day1                 # 07:00-19:00, one frame a minute
  python tools/make_carpark.py --seed 2 --season winter --shake 2 --out data/day2
  python tools/make_carpark.py --seed 4 --site 1 --out data/site1             # another car park

Writes into --out:
  day.mp4                time-lapse (frame i = start + i * interval)
  day.json               start time, interval, and the ground truth: occupancy of every bay in every frame
  empty.jpg              the lot before opening (overnight cars may be there!)
  layout.json            bay rows and aisles in metres (what you would measure with a tape)
  reference_points.json  8 painted-line corners: metres + where they appear in the frame (with click noise)
  calib/*.jpg            chessboard photos taken with the same camera (for calibrate_camera.py)
  camera_true.json       the true camera, only for checking the calibration

The scene: three rows of 10 bays (the far two back to back), real 3D car boxes (body + cabin,
painted and shaded by the sun), sun moving east to west with matching shadows (long in the
morning, evening and in winter), drifting clouds, camera auto-exposure, lens barrel distortion,
camera shake, pedestrians, cars driving along the aisles and cars caught half-way into a bay.
Car colours include greys that match the asphalt. Some drivers park over the line.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking.camera import Camera, look_at  # noqa: E402
from parking.lot import Lot  # noqa: E402

W, H = 1280, 720
MARGIN = 140                       # undistorted canvas margin (barrel distortion pulls from outside)
TEX_PPM = 40.0                     # ground texture, px per metre
TEX_X0, TEX_X1, TEX_Y0, TEX_Y1 = -19.0, 19.0, -4.0, 44.0
ROWS = [
    {"name": "A", "origin": [-13.0, 4.0], "count": 10, "bay_width": 2.6, "bay_depth": 5.2},
    {"name": "B", "origin": [-13.0, 15.2], "count": 10, "bay_width": 2.6, "bay_depth": 5.2},
    {"name": "C", "origin": [-13.0, 20.4], "count": 10, "bay_width": 2.6, "bay_depth": 5.2},
]
AISLES = [(-13.0, 9.6, 13.0, 14.8), (-13.0, 26.0, 13.0, 30.0)]   # metres, lighting reference
AISLE_Y = (12.2, 28.2)                                          # driving lines
COLOURS = {  # BGR, weight
    "white": ((226, 226, 223), 24), "silver": ((178, 180, 183), 17), "grey": ((104, 104, 107), 14),
    "black": ((34, 34, 37), 15), "navy": ((92, 48, 22), 5), "red": ((38, 40, 168), 7),
    "blue": ((165, 95, 40), 6), "beige": ((150, 182, 204), 5), "green": ((62, 102, 60), 3),
    "maroon": ((42, 30, 112), 4)}


SITES = {   # camera of each simulated car park: focal length, distortion, position, aim
    0: dict(f=900.0, dist=(-0.16, 0.035), eye=(0.5, -5.0, 18.0), target=(0.0, 15.0, 0.0)),
    1: dict(f=820.0, dist=(-0.22, 0.05), eye=(-5.0, -8.0, 16.5), target=(1.5, 15.5, 0.0)),
}


def true_camera(site=0):
    s = SITES[site]
    rng = np.random.default_rng(100 + site)
    K = np.array([[s["f"], 0, W / 2 + rng.uniform(-6, 6)], [0, s["f"], H / 2 + rng.uniform(-5, 5)], [0, 0, 1]])
    rvec, tvec = look_at(s["eye"], s["target"])
    return Camera(K, np.array([*s["dist"], 0.0, 0.0, 0.0]), rvec, tvec, (W, H))


# ---- ground texture ------------------------------------------------------------
def make_ground(rng):
    tw, th = int((TEX_X1 - TEX_X0) * TEX_PPM), int((TEX_Y1 - TEX_Y0) * TEX_PPM)
    lo = cv2.resize(rng.normal(0, 1, (th // 40, tw // 40)).astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
    mid = cv2.GaussianBlur(rng.normal(0, 1, (th, tw)).astype(np.float32), (0, 0), 3)
    base = 92 + 7 * lo + 5 * mid / (mid.std() + 1e-6) + rng.normal(0, 5, (th, tw))
    g = np.dstack([base * 1.03, base * 1.0, base * 0.97])

    def P(x, y):
        return (int(round((x - TEX_X0) * TEX_PPM)), int(round((y - TEX_Y0) * TEX_PPM)))
    # verges outside the paved area: dry grass/sand
    sand = np.dstack([110 + 10 * lo, 150 + 12 * lo, 165 + 12 * lo]) + rng.normal(0, 7, (th, tw, 3))
    paved = np.zeros((th, tw), np.uint8)
    cv2.rectangle(paved, P(-15.5, -1.0), P(15.5, 33.0), 255, -1)
    m = cv2.GaussianBlur(paved, (0, 0), 2)[..., None] / 255.0
    g = g * m + sand * (1 - m)
    # oil stains and tyre marks inside bays, cracks
    stain = np.zeros((th, tw), np.float32)
    for r in ROWS:
        for k in range(r["count"]):
            x = r["origin"][0] + (k + 0.5) * r["bay_width"]
            for _ in range(rng.integers(0, 3)):
                y = r["origin"][1] + rng.uniform(0.25, 0.75) * r["bay_depth"]
                cv2.ellipse(stain, P(x + rng.uniform(-0.5, 0.5), y), (int(rng.uniform(6, 22)), int(rng.uniform(5, 16))),
                            rng.uniform(0, 180), 0, 360, float(rng.uniform(10, 25)), -1, cv2.LINE_AA)
    g = np.clip(g - cv2.GaussianBlur(stain, (0, 0), 2)[..., None], 0, 255)
    for _ in range(14):
        p = np.array([rng.uniform(TEX_X0 + 4, TEX_X1 - 4), rng.uniform(0, 32)])
        pts = [p]
        for _ in range(6):
            p = p + rng.normal(0, 0.5, 2)
            pts.append(p)
        cv2.polylines(g, [np.array([P(*q) for q in pts], np.int32)], False, (60, 60, 62), 1, cv2.LINE_AA)
    # painted lines (slightly worn)
    paint = np.zeros((th, tw), np.float32)
    lw = max(2, int(0.12 * TEX_PPM))
    for r in ROWS:
        x0, y0 = r["origin"]
        for k in range(r["count"] + 1):
            x = x0 + k * r["bay_width"]
            cv2.line(paint, P(x, y0), P(x, y0 + r["bay_depth"]), 1.0, lw, cv2.LINE_AA)
    cv2.line(paint, P(-13, 4.0), P(13, 4.0), 1.0, lw, cv2.LINE_AA)
    cv2.line(paint, P(-13, 20.4), P(13, 20.4), 1.0, lw, cv2.LINE_AA)
    for y in AISLE_Y:                                   # direction arrows
        for x in (-8, 0, 8):
            cv2.arrowedLine(paint, P(x - 1.2, y), P(x + 1.2, y), 1.0, lw, cv2.LINE_AA, tipLength=0.35)
    wear = np.clip(0.75 + 0.35 * cv2.resize(rng.normal(0, 1, (th // 8, tw // 8)).astype(np.float32), (tw, th)), 0.35, 1)
    paint *= wear
    g = g * (1 - paint[..., None]) + np.array([214, 218, 220]) * paint[..., None]
    return g.astype(np.float32)


def tex_to_world():
    s = 1 / TEX_PPM
    return np.array([[s, 0, TEX_X0], [0, s, TEX_Y0], [0, 0, 1]])


# ---- sun, clouds, schedule -----------------------------------------------------
SEASONS = {"summer": (78.0, 5.2, 18.9), "spring": (60.0, 5.9, 18.1), "winter": (40.0, 6.6, 17.1)}


def sun(t_h, season):
    """Direction towards the sun, its elevation (deg, negative after sunset) and how much
    direct light there is (fades out over the last 8 degrees above the horizon)."""
    el_max, rise, set_ = SEASONS[season]
    frac = (t_h - rise) / (set_ - rise)
    el = el_max * np.sin(np.pi * frac) if 0 <= frac <= 1 else -5.0 * min(abs(frac), abs(frac - 1)) * 12
    az = 95 + 170 * np.clip(frac, 0, 1)                # degrees from +Y towards +X
    a, e = np.radians(az), np.radians(max(el, 2.0))
    direct = float(np.clip(el / 8.0, 0, 1))
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]), el, direct


def cloud_series(rng, n):
    c = np.ones(n)
    v = 0.0
    for i in range(1, n):
        v = 0.92 * v + rng.normal(0, 0.025)
        c[i] = np.clip(c[i - 1] + v * 0.3, 0.55, 1.0)
    cover = rng.uniform(0.0, 0.5)                    # cloudier days
    return np.clip(c - cover * (rng.random(n) < 1) * 0.3, 0.55, 1.0)


def schedule(rng, n_bays, t0, t1):
    """Cars (bay, arrive, leave, colour, ...) for one day: arrivals peak in the morning."""
    def rate(t):  # cars per hour
        return (14 * np.exp(-0.5 * ((t - 8.4) / 0.65) ** 2) + 6 * np.exp(-0.5 * ((t - 13.0) / 0.6) ** 2)
                + 2.0 * (t < 17))
    pref = np.ones(n_bays)
    pref[:10] *= 1.6                                   # row A, nearest the entrance, is popular
    pref *= rng.uniform(0.6, 1.4, n_bays)
    names, weights = list(COLOURS), np.array([w for _, w in COLOURS.values()], float)
    busy = np.full(n_bays, -1.0)                       # time the bay frees up
    cars = []
    for b in rng.choice(n_bays, rng.integers(2, 5), replace=False):   # overnight cars
        busy[b] = 99
        cars.append(_car(rng, b, t0 - 1, 99, names, weights))
    t = t0
    while t < t1:
        t += rng.exponential(1 / max(rate(t), 0.3))
        free = np.flatnonzero(busy < t)
        if t >= t1 or len(free) == 0:
            continue
        p = pref[free] / pref[free].sum()
        b = int(rng.choice(free, p=p))
        kind = rng.random()
        stay = rng.normal(8.0, 1.0) if kind < 0.35 else (rng.lognormal(np.log(1.5), 0.6) if kind < 0.8
                                                          else rng.uniform(0.15, 0.6))
        leave = t + max(0.1, stay)
        busy[b] = leave + rng.uniform(0.02, 0.2)
        cars.append(_car(rng, b, t, leave, names, weights))
    return cars


def _car(rng, bay, arrive, leave, names, weights):
    col = names[rng.choice(len(names), p=weights / weights.sum())]
    straddle = rng.random() < 0.04
    return {"bay": int(bay), "arrive": float(arrive), "leave": float(leave), "colour": col,
            "rgb": [int(np.clip(v * rng.uniform(0.92, 1.08), 0, 255)) for v in COLOURS[col][0]],
            "L": float(rng.uniform(4.1, 4.9)), "W": float(rng.uniform(1.72, 1.92)),
            "h": float(rng.uniform(1.35, 1.65)), "suv": bool(rng.random() < 0.25),
            "dx": float(rng.choice([-1, 1]) * rng.uniform(0.55, 0.85) if straddle else rng.normal(0, 0.18)),
            "dy": float(rng.normal(0, 0.25)), "yaw": float(rng.normal(0, 2.5)), "nose_in": bool(rng.random() < 0.7),
            "straddle": bool(straddle)}


# ---- 3D drawing ----------------------------------------------------------------
def box_corners(cx, cy, yaw, L, Wd, z0, z1):
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[-Wd / 2, -L / 2], [Wd / 2, -L / 2], [Wd / 2, L / 2], [-Wd / 2, L / 2]])
    xy = loc @ np.array([[c, s], [-s, c]]) + (cx, cy)
    return np.vstack([np.c_[xy, np.full(4, z0)], np.c_[xy, np.full(4, z1)]])


FACES = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]   # top, 4 sides


def car_boxes(car, bay_world):
    q = np.asarray(bay_world)
    centre = q.mean(0)
    along = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
    depth = (q[3] - q[0]) / np.linalg.norm(q[3] - q[0])
    cx, cy = centre + car["dx"] * along + car["dy"] * depth
    yaw = np.arctan2(depth[0], depth[1]) + np.radians(car["yaw"]) + (0 if car["nose_in"] else np.pi)
    return vehicle(cx, cy, yaw, car)


def vehicle(cx, cy, yaw, car):
    L, Wd, h = car["L"], car["W"], car["h"]
    body_h = 0.75 if not car["suv"] else 0.95
    cab_L = L * (0.5 if not car["suv"] else 0.62)
    off = -0.08 * L if not car["suv"] else -0.12 * L
    ox, oy = -np.sin(yaw) * off, np.cos(yaw) * off
    return [("body", box_corners(cx, cy, yaw, L, Wd, 0.18, body_h)),
            ("cabin", box_corners(cx + ox, cy + oy, yaw, cab_L, Wd * 0.86, body_h, h + (0.15 if car["suv"] else 0)))]


def draw_box(img, corners, cam_c, proj, colour, kind, sun_dir, light, gain):
    pts2 = proj(corners)
    for f in FACES:
        p3 = corners[list(f)]
        n = np.cross(p3[1] - p3[0], p3[3] - p3[0])
        n /= np.linalg.norm(n) + 1e-9
        if f != FACES[0]:
            n = -n if np.dot(n, p3.mean(0) - corners.mean(0)) < 0 else n
        else:
            n = np.array([0, 0, 1.0])
        if np.dot(n, cam_c - p3.mean(0)) <= 0:
            continue
        shade = (0.5 + 0.62 * light * max(0.0, float(np.dot(n, sun_dir)))) * gain
        col = np.array(colour, float)
        if kind == "cabin" and f != FACES[0]:
            col = np.array([58, 52, 48]) + 0.25 * col       # glass
        poly = np.round(pts2[list(f)] * 16).astype(np.int32)
        cv2.fillConvexPoly(img, poly, tuple(float(v) for v in np.clip(col * shade, 0, 255)), cv2.LINE_AA, 4)


def shadow_poly(corners, sun_dir):
    """Ground polygon (x, y) of the shadow of a box: project the corners along the sun ray."""
    lam = corners[:, 2] / sun_dir[2]
    g = corners[:, :2] - lam[:, None] * sun_dir[:2]
    return cv2.convexHull(g.astype(np.float32)).reshape(-1, 2)


# ---- distortion ------------------------------------------------------------------
def distortion_maps(cam):
    """For each output (distorted) pixel: where to read in the undistorted, margin-padded canvas."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.c_[xx.ravel(), yy.ravel()].reshape(-1, 1, 2)
    Kc = cam.K.copy()
    Kc[0, 2] += MARGIN
    Kc[1, 2] += MARGIN
    und = cv2.undistortPoints(pts, cam.K, cam.dist, R=None, P=Kc, criteria=
                              (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-4)).reshape(H, W, 2)
    return und[..., 0].copy(), und[..., 1].copy(), Kc


class Renderer:
    def __init__(self, cam, rng, season, site=0):
        self.cam, self.rng, self.season = cam, rng, season
        self.ground = make_ground(np.random.default_rng(200 + site))    # same car park every day
        self.mx, self.my, self.Kc = distortion_maps(cam)
        self.noise = [rng.normal(0, 1, (H, W, 3)).astype(np.float32) for _ in range(6)]
        yy, xx = np.mgrid[0:H, 0:W]
        r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W / 2) ** 2
        self.vignette = (1 - 0.18 * r2).astype(np.float32)[..., None]

    def render(self, t_h, cloud, objects, shake=(0.0, 0.0)):
        cam = self.cam
        R, _ = cv2.Rodrigues(cam.rvec)
        if shake != (0.0, 0.0):        # small pan/tilt of the camera (pole in the wind)
            dR, _ = cv2.Rodrigues(np.array([np.radians(shake[1]), np.radians(shake[0]), 0.0]))
            R = dR @ R
        t = (-R @ cam.centre()).reshape(3, 1)
        Kc = self.Kc

        def proj(P):
            P = np.asarray(P, float).reshape(-1, 3)
            q = (Kc @ (R @ P.T + t)).T
            return q[:, :2] / q[:, 2:3]
        cam_c = cam.centre()
        # ground truth for the stabiliser: how far the middle of the lot moved in the image
        p0 = (Kc @ (cv2.Rodrigues(cam.rvec)[0] @ np.array([0, 15.0, 0]) + cam.tvec.ravel())).ravel()
        p1 = (Kc @ (R @ np.array([0, 15.0, 0]) + t.ravel())).ravel()
        self.last_shift = [round(float(v), 2) for v in (p1[:2] / p1[2] - p0[:2] / p0[2])]
        sdir, el, direct = sun(t_h, self.season)
        light = np.clip((cloud - 0.55) / 0.45, 0, 1) * direct     # 1 = clear sky, sun well up
        sky = np.clip((el + 6) / 30, 0.12, 1.0)                     # daylight, incl. twilight
        gain = (0.3 + 0.8 * sky) * (0.65 + 0.35 * cloud)
        warm = np.clip(1 - max(el, 0) / 25, 0, 1)
        tint = np.array([1 - 0.16 * warm, 1.0, 1 + 0.12 * warm], np.float32)

        Hg = Kc @ np.c_[R[:, :2], t] @ tex_to_world()
        cw, ch = W + 2 * MARGIN, H + 2 * MARGIN
        img = cv2.warpPerspective(self.ground, Hg, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(130, 160, 170))
        # shadows (quarter size, then blurred: soft under cloud)
        qs = 0.25
        sh = np.zeros((int(ch * qs), int(cw * qs)), np.float32)
        ao = np.zeros_like(sh)
        for kind, boxes, _ in objects:
            for _, corners in boxes:
                gp = shadow_poly(corners, sdir)
                p = proj(np.c_[gp, np.zeros(len(gp))]) * qs
                cv2.fillPoly(sh, [np.round(p * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
            if kind in ("car", "moving"):
                fp = boxes[0][1][:4].copy()
                c = fp.mean(0)
                fp[:, :2] = c[:2] + (fp[:, :2] - c[:2]) * 1.1
                p = proj(fp) * qs
                cv2.fillConvexPoly(ao, np.round(p * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.6 + 2.5 * (1 - light))
        ao = cv2.GaussianBlur(ao, (0, 0), 1.5)
        shade = 1 - 0.58 * light * np.clip(sh, 0, 1) - 0.25 * np.clip(ao, 0, 1)
        img *= cv2.resize(shade, (cw, ch), interpolation=cv2.INTER_LINEAR)[..., None] * gain
        # objects, far to near
        order = sorted(objects, key=lambda o: -np.linalg.norm(o[1][0][1].mean(0) - cam_c))
        for kind, boxes, colour in order:
            for part, corners in boxes:
                draw_box(img, corners, cam_c, proj, colour, part, sdir, light, gain)
        out = cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = out * tint * self.vignette
        # auto-exposure: the camera pulls the mean part of the way back towards 115
        m = float(out.mean())
        out *= (115.0 / max(m, 1.0)) ** 0.55
        sigma = 2.0 + 5.0 * (1 - min(1.0, gain))
        n = self.noise[self.rng.integers(len(self.noise))]
        out += n * sigma
        return np.clip(out, 0, 255).astype(np.uint8)


def person(rng, x, y):
    col = [int(v) for v in rng.integers(30, 200, 3)]
    yaw = rng.uniform(0, np.pi)
    return ("person", [("body", box_corners(x, y, yaw, 0.32, 0.5, 0.0, rng.uniform(1.55, 1.85)))], col)


# ---- calibration photos ------------------------------------------------------------
def chessboard_photos(cam, rng, out, n=15, cols=9, rows=6, sq=0.03):
    out.mkdir(parents=True, exist_ok=True)
    ppm = 2000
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
        rv = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5)])
        Rb, _ = cv2.Rodrigues(rv)
        z = rng.uniform(0.45, 1.0)
        # spread the board over the whole frame, corners included (as the README tells users to)
        cx, cy = [(-0.55, -0.3), (0.55, -0.3), (0.55, 0.3), (-0.55, 0.3), (0, 0)][k % 5]
        tb = np.array([(cx + rng.uniform(-0.12, 0.12)) * z, (cy + rng.uniform(-0.08, 0.08)) * z, z]) \
            - Rb @ np.array([bw / ppm / 2, bh / ppm / 2, 0])
        A = np.array([[1 / ppm, 0, 0], [0, 1 / ppm, 0], [0, 0, 1]])
        Hb = Kc @ np.c_[Rb[:, :2], tb] @ A
        bg = np.full((H + 2 * MARGIN, W + 2 * MARGIN, 3), 0, np.float32)
        bg[:] = rng.uniform(90, 170, 3)
        bg += cv2.resize(rng.normal(0, 18, (12, 20, 3)).astype(np.float32), (bg.shape[1], bg.shape[0]))
        warped = cv2.warpPerspective(board, Hb, (bg.shape[1], bg.shape[0]), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(board.shape[:2], np.float32), Hb, (bg.shape[1], bg.shape[0]))[..., None]
        img = warped * mask + bg * (1 - mask)
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        img *= rng.uniform(0.8, 1.1)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.1)) + rng.normal(0, 2.5, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        ok, c = cv2.findChessboardCorners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (cols, rows))
        if ok and c.reshape(-1, 2).min() > 8 and c[..., 0].max() < W - 8 and c[..., 1].max() < H - 8:
            cv2.imwrite(str(out / f"calib_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            k += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1, help="the day: cars, weather, shake")
    ap.add_argument("--site", type=int, default=0, choices=sorted(SITES), help="the car park: camera and ground")
    ap.add_argument("--season", choices=["summer", "spring", "winter"], default="spring")
    ap.add_argument("--start", type=float, default=7.0, help="hour")
    ap.add_argument("--end", type=float, default=19.0, help="hour")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between frames")
    ap.add_argument("--shake", type=float, default=1.0, help="camera shake scale (0 = rock steady)")
    ap.add_argument("--fps", type=float, default=12.0, help="playback rate of the time-lapse video")
    ap.add_argument("--no-calib", action="store_true", help="skip the chessboard photos")
    ap.add_argument("--out", type=Path, default=Path("data/day"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    cam = true_camera(a.site)
    bays = Lot.from_rows(ROWS)
    cars = schedule(rng, len(bays), a.start, a.end)
    rend = Renderer(cam, rng, a.season, a.site)
    n = int(round((a.end - a.start) * 3600 / a.interval)) + 1
    times = a.start + np.arange(n) * a.interval / 3600
    clouds = cloud_series(rng, n)
    dt = a.interval / 3600
    occ = np.zeros((n, len(bays)), np.uint8)
    events = {"maneuver": [], "passing": [], "people": []}
    vw = cv2.VideoWriter(str(a.out / "day.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    shake_state = np.zeros(2)
    shifts = []
    for i, t in enumerate(times):
        objs = []
        for c in cars:
            if c["arrive"] <= t < c["leave"]:
                occ[i, c["bay"]] = 1
                objs.append(("car", car_boxes(c, bays[c["bay"]].world), c["rgb"]))
            elif (c["arrive"] - dt <= t < c["arrive"] or c["leave"] <= t < c["leave"] + dt) and rng.random() < 0.35:
                # caught while parking / pulling out: in the aisle, nose partly in the bay
                q = bays[c["bay"]].world
                mid = q.mean(0)
                # the bay's open end faces the aisle: rows A and C open at +y, row B at -y
                mouth, sign = (q[0, 1], -1) if 10 <= c["bay"] < 20 else (q[3, 1], 1)
                into = rng.uniform(0.6, 1.5)                # metres of the car inside the bay
                cy = mouth + sign * (c["L"] / 2 - into)
                yaw = rng.uniform(0.35, 0.8) * rng.choice([-1, 1])
                objs.append(("moving", vehicle(mid[0] + rng.uniform(-1, 1), cy, yaw, c), c["rgb"]))
                events["maneuver"].append([i, c["bay"]])
        if rng.random() < 0.06:                         # through traffic in an aisle
            fake = _car(rng, 0, 0, 0, list(COLOURS), np.array([w for _, w in COLOURS.values()], float))
            y = AISLE_Y[int(rng.random() < 0.3)] + rng.normal(0, 0.4)
            objs.append(("moving", vehicle(rng.uniform(-12, 12), y, np.pi / 2 + rng.normal(0, 0.1), fake), fake["rgb"]))
            events["passing"].append(i)
        if 7.5 < t < 18.5 and rng.random() < 0.25:     # pedestrians walking to/from cars
            for _ in range(rng.integers(1, 4)):
                objs.append(person(rng, rng.uniform(-13, 13), rng.choice([rng.uniform(9.4, 15), rng.uniform(25.8, 30),
                                                                          rng.uniform(4, 26)])))
            events["people"].append(i)
        shake_state = 0.6 * shake_state + rng.normal(0, 0.03, 2) * a.shake
        sh = shake_state + (rng.normal(0, 0.25, 2) * a.shake if rng.random() < 0.03 else 0)
        frame = rend.render(t, clouds[i], objs, (float(sh[0]), float(sh[1])))
        shifts.append(rend.last_shift)
        vw.write(frame)
        if i == 0:
            cv2.imwrite(str(a.out / "first.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    vw.release()
    # the lot before opening: overnight cars only
    objs = [("car", car_boxes(c, bays[c["bay"]].world), c["rgb"]) for c in cars if c["arrive"] < a.start]
    cv2.imwrite(str(a.out / "empty.jpg"), rend.render(a.start - 0.25, 0.95, objs), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # what a person would measure / click
    ref_world = []
    for r in (ROWS[0], ROWS[2]):
        x0, y0 = r["origin"]
        x1 = x0 + r["count"] * r["bay_width"]
        y1 = y0 + r["bay_depth"]
        ref_world += [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    ref_img = cam.project(np.array(ref_world)) + rng.normal(0, 0.8, (len(ref_world), 2))
    (a.out / "reference_points.json").write_text(json.dumps(
        {"note": "painted-line corners: metres on the ground and the pixel where each was clicked",
         "points": [{"world": w, "image": [round(float(u), 1), round(float(v), 1)]} for w, (u, v) in zip(ref_world, ref_img)]},
        indent=1))
    (a.out / "layout.json").write_text(json.dumps({"rows": ROWS, "aisles": AISLES}, indent=1))
    cam.save(a.out / "camera_true.json")
    (a.out / "day.json").write_text(json.dumps({
        "start_hour": a.start, "interval_s": a.interval, "season": a.season, "seed": a.seed, "site": a.site,
        "bays": [b.id for b in bays], "occupied": ["".join(map(str, r)) for r in occ],
        "cars": [{k: v for k, v in c.items() if k in ("bay", "arrive", "leave", "colour", "straddle")} for c in cars],
        "events": events, "clouds": np.round(clouds, 3).tolist(), "shift_px": shifts}))
    if not a.no_calib:
        chessboard_photos(cam, np.random.default_rng(a.seed + 1000), a.out / "calib")
    print(f"{n} frames, {len(cars)} cars, peak occupancy {occ.sum(1).max()}/{len(bays)} -> {a.out}")


if __name__ == "__main__":
    main()
