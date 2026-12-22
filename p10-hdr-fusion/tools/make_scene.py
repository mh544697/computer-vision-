#!/usr/bin/env python3
"""Synthetic high-contrast desert scenes and the exposure brackets a camera would take of them.

  python tools/make_scene.py --n 20 --seed 1 --out data/test            # 3-shot brackets, -2/0/+2 EV
  python tools/make_scene.py --n 20 --seed 2 --stops 5 --out data/test5 # 5 shots, -4..+4 EV
  python tools/make_scene.py --n 20 --seed 3 --motion --out data/ghost  # a person walks between shots

Every scene is a linear-light radiance map (relative units) of a sunlit street: sun and sky,
sunlit sand-coloured walls with bricks and windows, walls in shade, dark doorways and an arcade
with things to see inside (tiles, a sign), palm silhouettes, sand with cast shadows. Dynamic
range ~1:100 000 (sun excluded ~1:5 000).

The camera: a hidden response curve (gamma 1.8-2.6 plus a filmic toe and shoulder, per camera),
shot + read noise in linear light, 8-bit clipping, JPEG; the bracket is hand-held (each shot
shifted a few pixels); with --motion a person walks across between shots.

Per scene: <name>_<k>.jpg (shortest exposure first), <name>.json (exposure times, true shifts,
moving-object boxes, the true response curve), <name>_radiance.npy (truth at the middle shot).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 640


def noise_tex(rng, shape, scale, octaves=3):
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp = 1.0
    for o in range(octaves):
        s = max(2, int(scale / 2 ** o))
        n = rng.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[:h, :w]
        amp *= 0.5
    return out / (1.75)


def scene(rng, motion_frames=1):
    """Radiance (H, W, 3) float32 in linear RGB (BGR order) for each motion frame, the sun mask,
    and the person's box per frame."""
    sky_top, sky_hor = np.array([900, 520, 260.0]), np.array([1400, 1150, 950.0])
    y = np.linspace(0, 1, H)[:, None, None]
    rad = (sky_top * (1 - y) + sky_hor * y).astype(np.float32) * np.ones((1, W, 1), np.float32)
    horizon = int(H * rng.uniform(0.42, 0.55))
    # sun with glow
    sx, sy = int(rng.uniform(0.1, 0.9) * W), int(rng.uniform(0.05, 0.3) * H)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - sx, yy - sy).astype(np.float32)
    rad += (np.exp(-d / 40.0) * 2.5e4)[..., None] * np.array([0.85, 0.95, 1.0], np.float32)
    sun = d < 14
    rad[sun] = np.array([1.5e5, 1.7e5, 1.8e5], np.float32)
    sand_sun = np.array([520, 780, 1000.0])      # BGR, sunlit
    # ground: sunlit sand with ripples
    g = noise_tex(rng, (H - horizon, W), 40)
    rad[horizon:] = sand_sun * (1 + 0.12 * g)[..., None]
    # buildings: a row of blocks, each with a sunlit face and a shaded face
    x = int(rng.uniform(-40, 40))
    sun_left = sx < W / 2
    shadow_poly = []
    while x < W:
        bw = int(rng.uniform(140, 300))
        top = int(horizon - rng.uniform(0.25, 0.4) * H)
        base = horizon + int(rng.uniform(0.0, 0.08) * H)
        col = np.array([rng.uniform(380, 560), rng.uniform(620, 820), rng.uniform(820, 1050)])
        lit = rng.random() < 0.6
        face = col * (1.0 if lit else 0.045) * rng.uniform(0.85, 1.1)
        x0, x1 = max(0, x), min(W, x + bw)
        tex = noise_tex(rng, (base - top, x1 - x0), 24)
        bricks = ((np.arange(base - top)[:, None] % 14 < 1) | (((np.arange(x1 - x0)[None, :] + 14 *
                  ((np.arange(base - top)[:, None] // 14) % 2)) % 28) < 1)).astype(np.float32)
        rad[top:base, x0:x1] = face * (1 + 0.08 * tex - 0.25 * bricks)[..., None]
        # windows (dark, some with lit interiors) and a doorway with detail inside
        for _ in range(rng.integers(2, 6) if x1 - x0 > 60 else 0):
            wx, wy = int(rng.uniform(x0 + 10, x1 - 40)), int(rng.uniform(top + 15, max(top + 16, base - 90)))
            ww, wh = int(rng.uniform(18, 32)), int(rng.uniform(24, 40))
            rad[wy:wy + wh, wx:wx + ww] = (np.array([60, 40, 30.0]) if rng.random() < 0.3 else np.array([4, 4, 5.0]))
        dw, dh = int(rng.uniform(36, 70)), int(rng.uniform(70, 120))
        if x1 - x0 < dw + 12 or base - top < dh + 10:     # block cut by the frame edge: no door
            x += bw + int(rng.uniform(-10, 60))
            continue
        dx = int(rng.uniform(x0 + 5, x1 - dw - 5))
        door = np.zeros((dh, dw, 3), np.float32) + np.array([3.0, 3.6, 4.5])   # ~7 stops below the sun
        # tiles and a sign inside the doorway: detail that only a long exposure shows
        ty = np.arange(dh)[:, None]
        tx = np.arange(dw)[None, :]
        door *= (1 + 0.6 * (((ty // 8) + (tx // 8)) % 2))[..., None]
        sign = np.zeros((dh, dw), np.uint8)                  # putText only draws on 8-bit images
        cv2.putText(sign, "A", (dw // 4, dh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        door[sign > 0] = (9, 9, 12)
        rad[base - dh:base, dx:dx + dw] = door
        if lit:
            # the block casts a shadow on the sand, away from the sun
            sl = int(rng.uniform(30, 90))
            off = -1 if sun_left else 1
            shadow_poly.append(np.array([[x0, base], [x1, base], [x1 + off * sl * 2, base + sl], [x0 + off * sl * 2, base + sl]]))
        x += bw + int(rng.uniform(-10, 60))
    sh = np.zeros((H, W), np.uint8)
    for p in shadow_poly:
        cv2.fillConvexPoly(sh, p.astype(np.int32), 1)
    sh[:horizon] = 0
    rad[sh > 0] *= 0.06
    # an arcade in deep shade across part of the street with patterned floor
    if rng.random() < 0.7:
        ax0 = int(rng.uniform(0, W * 0.5))
        ax1 = min(W, ax0 + int(rng.uniform(W * 0.25, W * 0.45)))
        ay0, ay1 = horizon + 10, min(H, horizon + int(rng.uniform(80, 150)))
        # sky-lit shade: ~4-5 stops below direct sun, patterned tiles to see
        floor = (22 + 18 * (((np.arange(ay1 - ay0)[:, None] // 10) + (np.arange(ax1 - ax0)[None, :] // 10)) % 2))
        rad[ay0:ay1, ax0:ax1] = floor[..., None] * np.array([1.15, 1.1, 1.0])
        for px in range(ax0, ax1, 70):                                   # sunlit pillars
            rad[ay0 - 30:ay1, px:px + 10] = sand_sun * 0.9
    # palm silhouettes (against the sky they are dark but not black)
    for _ in range(rng.integers(0, 3)):
        px = int(rng.uniform(40, W - 40))
        cv2.line(rad, (px, horizon + 20), (px + int(rng.uniform(-20, 20)), horizon - int(H * 0.35)), (25, 30, 25), 7)
        cx, cy = px, horizon - int(H * 0.35)
        for a in np.linspace(0, 2 * np.pi, 9, endpoint=False):
            cv2.ellipse(rad, (cx + int(40 * np.cos(a)), cy + int(18 * np.sin(a))), (45, 8), np.degrees(a), 0, 360,
                        (30, 45, 30), -1)
    # a person: in shade or sun, walks between frames
    frames, boxes = [], []
    py = horizon + int(rng.uniform(0.15, 0.3) * H)
    px0 = rng.uniform(0.2, 0.7) * W
    step = rng.uniform(30, 60) * rng.choice([-1, 1])
    lit_person = rng.random() < 0.5
    pc = np.array([200, 120, 60.0]) if lit_person else np.array([4, 6, 8.0])
    ph, pw = int(rng.uniform(0.14, 0.2) * H), 26
    for k in range(motion_frames):
        r = rad.copy()
        px = int(px0 + step * (k - motion_frames // 2))
        cv2.rectangle(r, (px - pw // 2, py - ph), (px + pw // 2, py), tuple(float(v) for v in pc), -1)
        cv2.circle(r, (px, py - ph - 10), 11, tuple(float(v) * 1.3 for v in pc), -1)
        frames.append(r)
        boxes.append([px - pw // 2 - 2, py - ph - 22, pw + 4, ph + 24])
    return frames, sun, boxes


# ---- camera ------------------------------------------------------------------------------
def response_curve(rng):
    """Normalised exposure x in [0, 1] -> pixel value 0..255 (monotone), per camera."""
    gamma = rng.uniform(1.8, 2.6)
    toe, shoulder = rng.uniform(0.0, 0.04), rng.uniform(0.0, 0.25)
    x = np.linspace(0, 1, 4096)
    v = x ** (1 / gamma)
    v = v + toe * np.sin(np.pi * v) * (1 - v)                  # lifted shadows
    v = v - shoulder * 0.25 * np.sin(np.pi * v) ** 2 * v        # soft highlight roll-off
    v = (v - v.min()) / (v.max() - v.min())
    return x, v * 255.0


def expose(rad, t, crf, rng, full_well=1.0):
    """Radiance x time -> 8-bit image through the camera."""
    x, v = crf
    e = rad * t
    # photon shot noise + read noise, in units of the full-well
    sig = np.sqrt(np.maximum(e, 0) * 2e-4 + (1.5e-3) ** 2)
    e = e + rng.normal(0, 1, e.shape).astype(np.float32) * sig
    e = np.clip(e / full_well, 0, 1)
    z = np.interp(e, x, v)
    return np.clip(np.round(z), 0, 255).astype(np.uint8)


def shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stops", type=int, default=3, choices=[3, 5], help="3 shots (-2/0/+2 EV) or 5 (-4..+4 EV)")
    ap.add_argument("--motion", action="store_true", help="a person walks between the shots")
    ap.add_argument("--handheld", type=float, default=6.0, help="max shift between shots (px); 0 = tripod")
    ap.add_argument("--out", type=Path, default=Path("data/scenes"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    evs = [-2, 0, 2] if a.stops == 3 else [-4, -2, 0, 2, 4]
    for i in range(a.n):
        frames, sun, boxes = scene(rng, len(evs) if a.motion else 1)
        crf = response_curve(rng)
        ref = frames[len(frames) // 2]
        # auto-exposure: the middle shot puts the scene's 80th percentile luminance at ~0.35 of full well
        lum = ref.mean(2)
        t0 = 0.35 / np.percentile(lum[~sun], 80)
        times = [float(t0 * 2.0 ** ev) for ev in evs]
        shifts = [[0.0, 0.0] if k == len(evs) // 2 else [float(v) for v in rng.uniform(-a.handheld, a.handheld, 2)]
                  for k in range(len(evs))]
        name = f"scene_{i:03d}"
        for k, t in enumerate(times):
            r = frames[k] if a.motion else ref
            img = expose(r, t, crf, rng)
            if a.handheld:
                img = shift(img, *shifts[k])
            q = int(rng.integers(88, 97))
            cv2.imwrite(str(a.out / f"{name}_{k}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        np.save(a.out / f"{name}_radiance.npy", ref.astype(np.float32))
        (a.out / f"{name}.json").write_text(json.dumps({
            "exposure_times": times, "ev": evs, "shifts_px": shifts, "reference": len(evs) // 2,
            "motion_boxes": [[int(v) for v in b] for b in boxes] if a.motion else [], "crf_x": crf[0][::16].tolist(), "crf_z": crf[1][::16].tolist(),
            "dynamic_range": float(np.percentile(lum, 99.9) / max(np.percentile(lum, 0.5), 1e-6))}))
    print(f"{a.n} scenes x {len(evs)} exposures -> {a.out}")


if __name__ == "__main__":
    main()
