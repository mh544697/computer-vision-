#!/usr/bin/env python3
"""Render synthetic Ring-Road-style dashcam clips with exact lane ground truth.

The road is drawn top-down on a metric canvas (dashed white lane lines, a
solid yellow median edge, a solid white right edge, asphalt texture, bridge
shadows), then projected into a pinhole dashcam with a per-frame homography.
A concrete median barrier, light poles, other vehicles and the car's hood are
drawn in image space as distractors. The car drifts sideways so lane-departure
warnings can be scored. `--night` adds darkness, a headlight cone,
retro-reflective markings, tail-lights, glare and heavier sensor noise.

  python tools/make_dashcam.py --out data/day.mp4
  python tools/make_dashcam.py --night --seed 2 --out data/night.mp4

Writes <out>.mp4 plus <out>.json with, for every frame, the true x position
of the left/right lane lines at three image rows and the true lateral offset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540
F = 700.0            # focal length (px)
CAM_H = 1.30         # camera height above road (m)
CX, CY = W / 2, 0.48 * H   # principal point; horizon at CY (zero pitch)
LANE_W = 3.6
LINES = [(-5.4, "solid_yellow"), (-1.8, "dashed"), (1.8, "dashed"), (5.4, "solid_white")]
# canvas: X in [-12, 12] m at 60 px/m, Z in [3, 75] m at 20 px/m
XMIN, XMAX, ZMIN, ZMAX = -12.0, 12.0, 3.0, 75.0
SX, SZ = 60.0, 20.0
CW, CH = int((XMAX - XMIN) * SX), int((ZMAX - ZMIN) * SZ)
EVAL_ROWS = (0.62, 0.77, 0.92)  # fractions of H where ground truth is stored
DASH, GAP = 4.0, 8.0


def to_canvas(X, Z):
    return (X - XMIN) * SX, (ZMAX - Z) * SZ


def project(X, Z, cam_x, Y=0.0):
    """Ground point (X lateral, Z forward, Y height) -> image (u, v)."""
    Z = np.asarray(Z, float)
    return CX + F * (np.asarray(X, float) - cam_x) / Z, CY + F * (CAM_H - Y) / Z


def canvas_to_image_H(cam_x):
    ground = [(XMIN, ZMIN), (XMAX, ZMIN), (XMAX, ZMAX), (XMIN, ZMAX)]
    src = np.float32([to_canvas(X, Z) for X, Z in ground])
    dst = np.float32([project(X, Z, cam_x) for X, Z in ground])
    return cv2.getPerspectiveTransform(src, dst)


def asphalt_texture(rng):
    period_px = int((DASH + GAP) * SZ * 4)  # texture repeats every 4 dash periods
    small = rng.normal(0, 1, ((CH + period_px) // 4, CW // 4)).astype(np.float32)
    tex = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (CW, CH + period_px))
    fine = rng.normal(0, 1, tex.shape).astype(np.float32)
    g = 92 + 9 * tex + 5 * fine
    img = np.clip(np.dstack([g, g + 2, g + 4]), 0, 255).astype(np.uint8)
    # shoulders / sand beyond the edge lines
    for x0, x1, col in ((XMIN, -6.2, (95, 135, 165)), (6.6, XMAX, (110, 150, 180))):
        a, b = int(to_canvas(x0, 0)[0]), int(to_canvas(x1, 0)[0])
        img[:, a:b] = np.clip(img[:, a:b].astype(np.int16) + np.array(col, np.int16) - 95, 0, 255).astype(np.uint8)
    # old repair patches and tyre tracks: realistic edge distractors
    for _ in range(25):
        x = rng.uniform(-5, 5)
        z = rng.uniform(0, (CH + period_px) / SZ)
        w, l = rng.uniform(0.6, 2.5), rng.uniform(1, 6)
        cx, cz = (x - XMIN) * SX, z * SZ
        g = int(rng.integers(70, 112))
        cv2.rectangle(img, (int(cx), int(cz)), (int(cx + w * SX), int(cz + l * SZ)), (g, g + 2, g + 4), -1)
    return img, period_px


def lane_x(X0, Z, curve):
    return X0 + curve * Z ** 2


def draw_markings(canvas, travelled, curve, night):
    Zs = np.linspace(ZMIN, ZMAX, 160)
    white = (235, 235, 235) if not night else (255, 255, 255)
    yellow = (40, 190, 230)
    thick = int(0.15 * SX)
    for X0, kind in LINES:
        xs = lane_x(X0, Zs, curve)
        pts = np.stack(to_canvas(xs, Zs), axis=1)
        if kind.startswith("solid"):
            cv2.polylines(canvas, [pts.astype(np.int32)], False,
                          yellow if kind == "solid_yellow" else white, thick, cv2.LINE_AA)
            continue
        # dashes fixed to the road: phase from distance travelled
        z0 = ZMIN - ((travelled + ZMIN) % (DASH + GAP))
        while z0 < ZMAX:
            za, zb = max(z0, ZMIN), min(z0 + DASH, ZMAX)
            if zb > za:
                zz = np.linspace(za, zb, 8)
                p = np.stack(to_canvas(lane_x(X0, zz, curve), zz), axis=1)
                cv2.polylines(canvas, [p.astype(np.int32)], False, white, thick, cv2.LINE_AA)
            z0 += DASH + GAP


def render_clip(seed, n_frames, night, fps=30):
    rng = np.random.default_rng(seed)
    tex, period = asphalt_texture(rng)
    speed = rng.uniform(18, 25)  # m/s (65-90 km/h)
    t = np.arange(n_frames) / fps
    # lateral drift: slow wander + two deliberate drifts toward the lines
    drift = 0.35 * np.sin(2 * np.pi * t / rng.uniform(7, 11))
    for _ in range(2):
        tc, dur, amp = rng.uniform(1.5, n_frames / fps - 1.5), rng.uniform(1.5, 2.5), rng.choice([-1, 1]) * rng.uniform(0.75, 1.05)
        drift += amp * np.exp(-0.5 * ((t - tc) / (dur / 2.5)) ** 2)
    curve = rng.uniform(-4e-4, 4e-4) * np.sin(2 * np.pi * t / rng.uniform(12, 20) + rng.uniform(0, 6))
    vehicles = [dict(X=rng.choice([-3.6, 0.0, 3.6]), Z=rng.uniform(18, 60), v=rng.uniform(-3, 2),
                     col=tuple(int(c) for c in rng.integers(30, 220, 3))) for _ in range(3)]
    shadows = [rng.uniform(40, 400) for _ in range(3)]  # bridge shadows, metres ahead along the route

    sky = np.zeros((H, W, 3), np.uint8)
    for y in range(int(CY) + 1):
        a = y / CY
        sky[y] = (np.array([235, 200, 160]) * (1 - a) + np.array([215, 215, 210]) * a) if not night \
            else (np.array([25, 12, 8]) * (1 - a) + np.array([40, 30, 28]) * a)
    skyline = sky.copy()
    x = 0
    while x < W:  # distant buildings
        bw, bh = int(rng.integers(20, 70)), int(rng.integers(8, 45))
        col = (150, 160, 170) if not night else (30, 25, 25)
        cv2.rectangle(skyline, (x, int(CY) - bh), (x + bw, int(CY) + 2), col, -1)
        if night:
            for _ in range(int(rng.integers(0, 4))):
                wx, wy = x + int(rng.integers(2, max(3, bw - 3))), int(CY) - int(rng.integers(2, max(3, bh - 2)))
                cv2.rectangle(skyline, (wx, wy), (wx + 2, wy + 2), (90, 200, 240), -1)
        x += bw + int(rng.integers(0, 15))
    ground_fill = np.full((H, W, 3), (100, 140, 170) if not night else (12, 14, 16), np.uint8)
    base = np.where(np.arange(H)[:, None, None] <= CY, skyline, ground_fill)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cone = np.clip(1.15 - np.sqrt(((xx - CX) / (0.75 * W)) ** 2 + ((yy - H) / (0.55 * H)) ** 2), 0, 1) ** 1.6
    cone = cv2.merge([cone] * 3)
    noise_bank = [rng.normal(0, 9 if night else 3, (H, W, 3)).astype(np.int16) for _ in range(6)]
    hood = np.array([[0, H], [0, int(0.94 * H)], [int(0.2 * W), int(0.925 * H)], [int(0.8 * W), int(0.925 * H)],
                     [W, int(0.94 * H)], [W, H]], np.int32)

    frames, gt = [], []
    travelled = 0.0
    for i in range(n_frames):
        cam_x, c = float(drift[i]), float(curve[i])
        off = int(((travelled * SZ) % period))
        canvas = tex[period - off: period - off + CH].copy()
        for s in shadows:  # bridge shadows crossing the road
            z = s - travelled % 450
            if ZMIN - 6 < z < ZMAX:
                a, b = to_canvas(0, z)[1], to_canvas(0, z + 6)[1]
                canvas[int(max(0, b)):int(max(0, a))] = (canvas[int(max(0, b)):int(max(0, a))] * 0.45).astype(np.uint8)
        draw_markings(canvas, travelled, c, night)
        Hm = canvas_to_image_H(cam_x)
        road = cv2.warpPerspective(canvas, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpPerspective(np.full((CH, CW), 255, np.uint8), Hm, (W, H))
        frame = base.copy()
        frame[mask > 0] = road[mask > 0]
        # haze near the horizon
        haze_rows = slice(int(CY), int(CY) + 25)
        frame[haze_rows] = cv2.addWeighted(frame[haze_rows], 0.6, base[int(CY) - 1:int(CY)].repeat(25, 0), 0.4, 0)

        # median barrier (left of the yellow line) and light poles
        Zs = np.linspace(ZMIN + 0.5, ZMAX, 60)
        Xb = lane_x(-6.0, Zs, c)
        ub, vb = project(Xb, Zs, cam_x)
        _, vt = project(Xb, Zs, cam_x, Y=0.85)
        poly = np.concatenate([np.stack([ub, vb], 1), np.stack([ub, vt], 1)[::-1]]).astype(np.int32)
        cv2.fillPoly(frame, [poly], (150, 155, 160) if not night else (35, 35, 38), cv2.LINE_AA)
        for zp in np.arange(ZMIN + 2 - travelled % 30, ZMAX, 30.0):
            if zp < ZMIN + 1:
                continue
            u0, v0 = project(lane_x(-6.0, zp, c), zp, cam_x, Y=0.85)
            u1, v1 = project(lane_x(-6.0, zp, c), zp, cam_x, Y=9.0)
            cv2.line(frame, (int(u0), int(v0)), (int(u1), int(v1)), (110, 110, 115), max(1, int(F * 0.15 / zp)), cv2.LINE_AA)
            if night:
                cv2.circle(frame, (int(u1), int(v1)), max(2, int(F * 0.4 / zp)), (170, 230, 255), -1, cv2.LINE_AA)

        # other vehicles (far to near so near ones occlude)
        for vh in sorted(vehicles, key=lambda d: -d["Z"]):
            vh["Z"] += vh["v"] / fps
            if vh["Z"] < 9:
                vh["Z"] = rng.uniform(45, 70)
            if vh["Z"] > 75:
                vh["Z"] = 20
            Z, X = vh["Z"], lane_x(vh["X"], vh["Z"], c)
            ul, vbot = project(X - 0.9, Z, cam_x)
            ur, vtop = project(X + 0.9, Z, cam_x, Y=1.5)
            p1, p2 = (int(ul), int(vtop)), (int(ur), int(vbot))
            body = vh["col"] if not night else tuple(int(v * 0.15) for v in vh["col"])
            cv2.rectangle(frame, p1, p2, body, -1)
            hgt = p2[1] - p1[1]
            cv2.rectangle(frame, (p1[0] + 2, p1[1] + 2), (p2[0] - 2, p1[1] + hgt // 3), (40, 40, 40) if not night else (8, 8, 8), -1)
            cv2.rectangle(frame, (p1[0], p2[1] - 2), (p2[0], p2[1] + max(2, hgt // 10)), (20, 20, 20), -1)  # shadow
            if night:
                r = max(2, int(F * 0.12 / Z))
                for ux in (p1[0] + r, p2[0] - r):
                    cv2.circle(frame, (ux, p1[1] + hgt // 2), 2 * r, (30, 30, 200), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ux, p1[1] + hgt // 2), r, (180, 180, 255), -1, cv2.LINE_AA)

        if night:
            lit = (frame.astype(np.float32) * (0.10 + 1.1 * cone))
            glow = cv2.GaussianBlur(np.where(frame > 200, frame, 0).astype(np.float32), (0, 0), 6)
            frame = np.clip(lit + 0.8 * glow, 0, 255).astype(np.uint8)
        cv2.fillPoly(frame, [hood], (25, 25, 28) if not night else (6, 6, 8), cv2.LINE_AA)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.8)
        frame = np.clip(frame.astype(np.int16) + noise_bank[i % len(noise_bank)], 0, 255).astype(np.uint8)
        frames.append(frame)

        rows = {}
        for fr in EVAL_ROWS:
            v = fr * H
            Z = F * CAM_H / (v - CY)
            rows[f"{fr:.2f}"] = {
                "y": v,
                "left": float(project(lane_x(-1.8, Z, c), Z, cam_x)[0]),
                "right": float(project(lane_x(1.8, Z, c), Z, cam_x)[0]),
            }
        gt.append({"frame": i, "offset_m": cam_x, "curve": c, "rows": rows,
                   "departure": "right" if cam_x > 0.6 else "left" if cam_x < -0.6 else "none"})
        travelled += speed / fps
    return frames, gt, dict(seed=seed, night=night, fps=fps, speed_mps=round(float(speed), 2),
                            lane_width_m=LANE_W, departure_threshold_m=0.6, size=[W, H])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/day.mp4"))
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--night", action="store_true")
    a = ap.parse_args(argv)
    frames, gt, meta = render_clip(a.seed, int(a.seconds * 30), a.night)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for f in frames:
        wr.write(f)
    wr.release()
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "frames": gt}))
    print(f"wrote {len(frames)} frames -> {a.out} (+ ground truth {a.out.with_suffix('.json').name})")


if __name__ == "__main__":
    main()
