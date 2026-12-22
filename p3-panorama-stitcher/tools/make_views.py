#!/usr/bin/env python3
"""Render an overlapping photo series of a synthetic Egyptian skyline with known geometry.

A wide scene (pyramids, minarets and domes, Cairo blocks with windows, palms,
signs, sand and pavement texture) is painted on a cylinder. A virtual phone
camera then rotates about the vertical axis with hand-held pitch/roll jitter
and takes overlapping shots. Each shot gets its own exposure gain, vignetting,
noise and JPEG compression, like a real hand-held series. File names are
shuffled so that the stitcher must discover the order by itself.

  python tools/make_views.py --n 5 --overlap 0.4 --out data/set1
  python tools/make_views.py --n 6 --distractor --out data/set2   # + one unrelated photo

Writes IMG_*.jpg plus truth.json (yaw of every shot, true left-to-right order).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE_DEG = 260.0


def _font(size):
    for n in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def noise(rng, h, w, scale, octaves=4):
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        s = max(2, int(scale / 2 ** o))
        small = rng.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += amp * cv2.resize(small, (w + 2 * s, h + 2 * s), interpolation=cv2.INTER_CUBIC)[s:s + h, s:s + w]
        amp *= 0.55
    return out / 2.0


def make_scene(rng, W=9000, H=2300):
    horizon = int(0.5 * H)
    sky = np.zeros((H, W, 3), np.float32)
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    sky[..., 0] = 235 - 40 * t  # B
    sky[..., 1] = 200 - 15 * t
    sky[..., 2] = 150 + 40 * t
    clouds = np.clip(noise(rng, H, W, 220, 5), 0, None)
    sky += (clouds[..., None] * 40) * (1 - t[..., None])
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8)[..., ::-1].copy())
    d = ImageDraw.Draw(img)

    x = 150
    while x < W - 400:  # skyline objects, left to right
        kind = rng.choice(["pyramid", "block", "block", "minaret", "dome", "palm", "tower"])
        if kind == "pyramid":
            bw = int(rng.integers(500, 900))
            top = horizon - int(0.62 * bw)
            d.polygon([(x, horizon), (x + bw // 2, top), (x + bw, horizon)], fill=(205, 170, 110))
            d.polygon([(x + bw // 2, top), (x + bw, horizon), (x + int(0.62 * bw), horizon)], fill=(160, 125, 80))
            for k in range(1, 14):  # stone courses
                yy = top + k * (horizon - top) // 14
                half = (yy - top) * (bw / 2) / (horizon - top)
                d.line([(x + bw // 2 - half, yy), (x + bw // 2 + half, yy)], fill=(170, 135, 90), width=2)
            x += bw + int(rng.integers(40, 160))
        elif kind in ("block", "tower"):
            bw = int(rng.integers(160, 420)) if kind == "block" else int(rng.integers(90, 150))
            bh = int(rng.integers(220, 600)) if kind == "block" else int(rng.integers(600, 900))
            col = tuple(int(c) for c in rng.integers(120, 230, 3))
            d.rectangle([x, horizon - bh, x + bw, horizon], fill=col, outline=(60, 60, 60), width=3)
            ww, wh = int(rng.integers(14, 26)), int(rng.integers(18, 30))
            gx, gy = int(rng.integers(10, 20)), int(rng.integers(14, 24))
            for wy in range(horizon - bh + 20, horizon - 40, wh + gy):
                for wx in range(x + 12, x + bw - ww - 8, ww + gx):
                    lit = rng.random()
                    wc = (40, 50, 70) if lit < 0.6 else (190, 210, 230) if lit < 0.85 else (90, 140, 180)
                    d.rectangle([wx, wy, wx + ww, wy + wh], fill=wc)
            if rng.random() < 0.5:  # rooftop water tanks / dishes
                d.ellipse([x + 20, horizon - bh - 30, x + 60, horizon - bh], fill=(220, 220, 220), outline=(80, 80, 80))
            x += bw + int(rng.integers(10, 80))
        elif kind == "minaret":
            bw = 46
            bh = int(rng.integers(650, 900))
            d.rectangle([x, horizon - bh, x + bw, horizon], fill=(225, 215, 190), outline=(100, 90, 70), width=2)
            for k in range(3):
                yy = horizon - bh + 120 + k * 180
                d.rectangle([x - 14, yy, x + bw + 14, yy + 16], fill=(180, 165, 140))
            d.polygon([(x, horizon - bh), (x + bw // 2, horizon - bh - 90), (x + bw, horizon - bh)], fill=(90, 120, 90))
            x += bw + int(rng.integers(30, 120))
        elif kind == "dome":
            bw = int(rng.integers(260, 420))
            d.rectangle([x, horizon - 200, x + bw, horizon], fill=(215, 200, 170), outline=(90, 80, 60), width=2)
            d.pieslice([x + 20, horizon - 200 - (bw - 40) // 2, x + bw - 20, horizon - 200 + (bw - 40) // 2],
                       180, 360, fill=(110, 150, 140), outline=(60, 80, 70), width=3)
            for k in range(5):
                ax = x + 25 + k * (bw - 50) // 4
                d.rectangle([ax, horizon - 150, ax + 20, horizon - 60], fill=(70, 60, 50))
            x += bw + int(rng.integers(30, 120))
        elif kind == "palm":
            th = int(rng.integers(260, 420))
            d.line([(x, horizon), (x + 15, horizon - th)], fill=(110, 80, 50), width=16)
            for a in np.linspace(0, 2 * np.pi, 9, endpoint=False):
                ex = x + 15 + int(140 * np.cos(a))
                ey = horizon - th + int(70 * np.sin(a)) + 30
                d.line([(x + 15, horizon - th), (ex, ey)], fill=(40, 110, 50), width=10)
            x += int(rng.integers(80, 200))
    arr = np.array(img)[..., ::-1].astype(np.float32)
    # ground: sand + a paved road, with multi-octave texture
    g = noise(rng, H - horizon, W, 60, 5)
    ground = np.stack([110 + 25 * g, 150 + 28 * g, 185 + 30 * g], axis=-1)
    road_y = int(0.25 * (H - horizon))
    ground[road_y:road_y + 160] = np.stack([70 + 15 * g[road_y:road_y + 160]] * 3, axis=-1)
    arr[horizon:] = ground
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)[..., ::-1].copy())
    d = ImageDraw.Draw(img)
    for _ in range(14):  # road signs with text
        sx = int(rng.integers(100, W - 500))
        sy = int(rng.integers(horizon + 40, horizon + 200))
        txt = str(rng.choice(["CAIRO", "MSA", "GIZA", "NILE", "CSE381", "EXIT 5", "AL-AZHAR", "MAADI"]))
        f = _font(int(rng.integers(40, 70)))
        tw = int(d.textlength(txt, font=f))
        d.rectangle([sx - 15, sy - 10, sx + tw + 15, sy + 80], fill=(20, 110, 60), outline=(240, 240, 240), width=4)
        d.text((sx, sy), txt, font=f, fill=(250, 250, 250))
    return np.array(img)[..., ::-1].copy(), horizon


def render_view(scene, yaw_deg, pitch_deg, roll_deg, f, size, horizon, scene_deg=SCENE_DEG):
    Hs, Ws = scene.shape[:2]
    fc = Ws / np.radians(scene_deg)  # cylinder px per radian
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1)
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    d = rays @ (Ry @ Rx @ Rz).T
    theta = np.arctan2(d[..., 0], d[..., 2])
    hgt = d[..., 1] / np.hypot(d[..., 0], d[..., 2])
    mx = (fc * theta + Ws / 2).astype(np.float32)
    my = (fc * hgt + horizon - 0.04 * Hs).astype(np.float32)  # eye level just above the horizon
    return cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def photo_effects(img, rng):
    h, w = img.shape[:2]
    gain = rng.uniform(0.78, 1.2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vig = 1 - 0.28 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    out = img.astype(np.float32) * gain * vig[..., None] * rng.uniform(0.95, 1.05, 3)
    out += rng.normal(0, 2.5, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(82, 94))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), gain


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--overlap", type=float, default=0.4)
    ap.add_argument("--hfov", type=float, default=62.0, help="horizontal field of view of the virtual phone (deg)")
    ap.add_argument("--size", default="1280x960")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--distractor", action="store_true", help="add one photo of an unrelated scene")
    ap.add_argument("--out", type=Path, default=Path("data/set1"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    scene, horizon = make_scene(rng)
    w, h = (int(v) for v in a.size.split("x"))
    f = (w / 2) / np.tan(np.radians(a.hfov / 2))
    step = a.hfov * (1 - a.overlap)
    yaws = (np.arange(a.n) - (a.n - 1) / 2) * step + rng.normal(0, 1.0, a.n)
    if yaws.max() + a.hfov / 2 > SCENE_DEG / 2 - 2:
        raise SystemExit("too many shots for the scene width; lower --n or raise --overlap")
    a.out.mkdir(parents=True, exist_ok=True)
    names = [f"IMG_{k:02d}.jpg" for k in rng.permutation(a.n)]  # shuffled names
    shots = []
    for k in range(a.n):
        view = render_view(scene, yaws[k], rng.normal(0, 1.5), rng.normal(0, 1.2), f, (w, h), horizon)
        view, gain = photo_effects(view, rng)
        cv2.imwrite(str(a.out / names[k]), view, [cv2.IMWRITE_JPEG_QUALITY, 95])
        shots.append({"file": names[k], "yaw_deg": round(float(yaws[k]), 3), "gain": round(float(gain), 3)})
    truth = {"focal_px": round(float(f), 2), "hfov_deg": a.hfov, "overlap": a.overlap,
             "order_left_to_right": [s["file"] for s in shots], "shots": shots}
    if a.distractor:
        other, hz = make_scene(np.random.default_rng(a.seed + 1000))
        view, _ = photo_effects(render_view(other, 10, 0, 0, f, (w, h), hz), rng)
        cv2.imwrite(str(a.out / "IMG_99.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 95])
        truth["distractor"] = "IMG_99.jpg"
    (a.out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {a.n} views{' + 1 distractor' if a.distractor else ''} to {a.out} "
          f"(f={f:.0f}px, step={step:.1f} deg, total span {np.ptp(yaws) + a.hfov:.0f} deg)")


if __name__ == "__main__":
    main()
