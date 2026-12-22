#!/usr/bin/env python3
"""Generate realistic 'phone photos' of pages and ID cards with known corners.

Real photos are what the brief asks for (30-50 self-captured images), but a
synthetic set with exact ground-truth corners lets you *measure* the detector
and catch regressions. Every image is a clean page rendered from scratch,
warped by a random homography onto a random desk, then hit with lighting
gradients, a hand/phone shadow, blur, sensor noise and JPEG compression.

  python tools/make_synthetic.py --n 40 --out data/synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SENTENCES = [
    "A homography maps one plane onto another and needs four point pairs.",
    "Edges are where the image gradient is large, and Canny keeps only the thin ridges.",
    "Adaptive thresholding compares every pixel with the mean of its own neighbourhood.",
    "Perspective makes the far edge of a page look shorter than the near edge.",
    "Contours are traced around connected white regions of a binary image.",
    "The Hough transform lets every edge pixel vote for the lines that pass through it.",
    "Lecture notes are easier to share once they are flat, sharp and evenly lit.",
    "Gaussian smoothing removes sensor noise before the gradient is computed.",
    "RANSAC fits a model while ignoring the points that do not agree with it.",
    "A scanned page should have white paper, black ink and straight margins.",
    "Camera calibration recovers the focal length and the lens distortion.",
    "Morphological closing fills small holes and joins nearby strokes.",
]
FIRST = ["Mariam", "Omar", "Laila", "Youssef", "Nour", "Karim", "Salma", "Hassan"]
LAST = ["Adel", "Mostafa", "Samir", "Fathy", "Nabil", "Ezzat", "Rashad", "Galal"]


def _font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"]
    for n in names:
        for d in ("", "/usr/share/fonts/truetype/dejavu/"):
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                pass
    return ImageFont.load_default(size=size)


def make_page(rng) -> np.ndarray:
    W, H = 1240, 1754  # A4 at 150 dpi
    im = Image.new("RGB", (W, H), (250, 250, 246))
    d = ImageDraw.Draw(im)
    m = 110
    d.text((m, 110), "CSE381 Computer Vision", font=_font(54, True), fill=(20, 20, 20))
    d.text((m, 185), f"Lecture {rng.integers(1, 15)} notes - page {rng.integers(1, 9)}",
           font=_font(30), fill=(60, 60, 60))
    d.line((m, 245, W - m, 245), fill=(30, 30, 30), width=3)
    y, f = 290, _font(27)
    for _ in range(int(rng.integers(3, 5))):
        para = " ".join(rng.choice(SENTENCES, size=3, replace=False))
        line = ""
        for word in para.split():
            if d.textlength(line + " " + word, font=f) > W - 2 * m:
                d.text((m, y), line.strip(), font=f, fill=(25, 25, 25))
                y += 40
                line = ""
            line += " " + word
        d.text((m, y), line.strip(), font=f, fill=(25, 25, 25))
        y += 70
    # a small table
    rows, cols = 4, 3
    tw, th = W - 2 * m, 60
    for r in range(rows + 1):
        d.line((m, y + r * th, m + tw, y + r * th), fill=(40, 40, 40), width=2)
    for c in range(cols + 1):
        d.line((m + c * tw // cols, y, m + c * tw // cols, y + rows * th), fill=(40, 40, 40), width=2)
    heads = ["Step", "Operation", "Output"]
    body = [["1", "Canny", "edge map"], ["2", "approxPolyDP", "4 corners"], ["3", "warpPerspective", "flat page"]]
    for c, t in enumerate(heads):
        d.text((m + c * tw // cols + 15, y + 15), t, font=_font(26, True), fill=(20, 20, 20))
    for r, row in enumerate(body, 1):
        for c, t in enumerate(row):
            d.text((m + c * tw // cols + 15, y + r * th + 15), t, font=_font(26), fill=(30, 30, 30))
    d.text((W // 2 - 20, H - 120), str(rng.integers(1, 99)), font=_font(26), fill=(60, 60, 60))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def make_id_card(rng) -> np.ndarray:
    """A clearly fictional 'SPECIMEN' student card (ID-1 proportions)."""
    W, H = 1012, 638
    band = tuple(int(v) for v in rng.choice([(23, 92, 160), (140, 30, 45), (20, 110, 80)]))
    im = Image.new("RGB", (W, H), (236, 238, 242))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 120), fill=band)
    d.text((40, 30), "SAMPLE UNIVERSITY", font=_font(46, True), fill=(255, 255, 255))
    d.text((W - 300, 45), "STUDENT CARD", font=_font(30, True), fill=(255, 255, 255))
    d.rectangle((40, 160, 290, 470), fill=(190, 196, 205), outline=(90, 90, 90), width=3)
    d.ellipse((115, 200, 215, 300), fill=(120, 126, 136))
    d.rounded_rectangle((85, 315, 245, 470), radius=60, fill=(120, 126, 136))
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    fields = [("Name", name), ("ID No.", f"{rng.integers(10**7, 10**8)}"),
              ("Faculty", "Engineering"), ("Valid to", f"06/{rng.integers(2027, 2031)}")]
    for i, (k, v) in enumerate(fields):
        d.text((330, 170 + i * 75), k, font=_font(26), fill=(90, 90, 90))
        d.text((330, 200 + i * 75), v, font=_font(34, True), fill=(20, 20, 20))
    x = 330
    while x < W - 60:  # barcode-like stripes
        wbar = int(rng.integers(2, 8))
        d.rectangle((x, 500, x + wbar, 590), fill=(15, 15, 15))
        x += wbar + int(rng.integers(3, 9))
    d.text((40, 520), "SPECIMEN", font=_font(40, True), fill=(200, 40, 40))
    card = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    # rounded corners (the alpha is handled by the caller's mask)
    return card


def make_background(rng, h, w) -> np.ndarray:
    kind = rng.choice(["wood", "dark", "fabric", "grey", "light"], p=[0.3, 0.2, 0.2, 0.15, 0.15])
    sh, sw = h // 4, w // 4
    noise = rng.normal(0, 1, (sh, sw)).astype(np.float32)
    if kind == "wood":
        x = np.linspace(0, 1, sw, dtype=np.float32)[None, :]
        yy = np.linspace(0, 1, sh, dtype=np.float32)[:, None]
        grain = np.sin(60 * (x + 0.05 * np.sin(8 * yy) + 0.02 * cv2.GaussianBlur(noise, (0, 0), 8)))
        base = np.array([60, 105, 150], np.float32)
        img = base[None, None, :] * (0.8 + 0.15 * grain[..., None] + 0.04 * noise[..., None])
    else:
        base = {"dark": [45, 45, 50], "fabric": [110, 70, 60], "grey": [150, 150, 145], "light": [195, 200, 205]}[kind]
        base = np.array(base, np.float32) * rng.uniform(0.85, 1.15, 3).astype(np.float32)
        tex = cv2.GaussianBlur(noise, (0, 0), 1.5 if kind == "fabric" else 6)
        img = base[None, None, :] * (1 + 0.08 * tex[..., None])
    img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    return img, str(kind)


def random_quad(rng, cw, ch, pw, ph):
    """Destination quad for a page of size (pw, ph) in a canvas (cw, ch)."""
    fill = rng.uniform(0.5, 0.78)
    s = fill * min(cw / pw, ch / ph)
    w, h = pw * s, ph * s
    q = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    # perspective tilt: shrink the far (top) edge
    tilt = rng.uniform(0.0, 0.16)
    q[0, 0] *= 1 - tilt
    q[1, 0] *= 1 - tilt
    q += rng.uniform(-0.04, 0.04, q.shape) * [w, h]
    a = np.radians(rng.uniform(-22, 22))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = q @ R.T
    c = np.array([cw / 2, ch / 2]) + rng.uniform(-0.08, 0.08, 2) * [cw, ch]
    q += c
    # keep the whole page inside the frame (with a margin), shrinking if needed
    margin = 25
    span = q.max(axis=0) - q.min(axis=0)
    k = min(1.0, (cw - 2 * margin) / span[0], (ch - 2 * margin) / span[1])
    q = c + (q - c) * k
    lo, hi = q.min(axis=0), q.max(axis=0)
    shift = np.maximum(0, margin - lo) - np.maximum(0, hi - (np.array([cw, ch]) - margin))
    return (q + shift).astype(np.float32)


def render_photo(rng, kind):
    page = make_page(rng) if kind == "page" else make_id_card(rng)
    ph, pw = page.shape[:2]
    portrait = kind == "page"
    cw, ch = (1200, 1600) if portrait else (1600, 1200)
    bg, bg_kind = make_background(rng, ch, cw)
    quad = random_quad(rng, cw, ch, pw, ph)
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, quad)
    mask_src = np.full((ph, pw), 255, np.uint8)
    if kind == "id":  # rounded card corners
        mask_src[:] = 0
        cv2.rectangle(mask_src, (30, 0), (pw - 31, ph - 1), 255, -1)
        cv2.rectangle(mask_src, (0, 30), (pw - 1, ph - 31), 255, -1)
        for cx, cy in ((30, 30), (pw - 31, 30), (pw - 31, ph - 31), (30, ph - 31)):
            cv2.circle(mask_src, (cx, cy), 30, 255, -1, cv2.LINE_AA)
    warped = cv2.warpPerspective(page, H, (cw, ch), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(mask_src, H, (cw, ch), flags=cv2.INTER_LINEAR)
    # soft contact shadow under the page
    sh = cv2.GaussianBlur(mask, (0, 0), 12)
    sh = np.roll(sh, (8, 6), axis=(0, 1))
    bg = cv2.multiply(bg, cv2.merge([255 - (sh // 3)] * 3), scale=1 / 255)
    m3 = cv2.merge([mask] * 3)
    img = cv2.add(cv2.multiply(warped, m3, scale=1 / 255), cv2.multiply(bg, 255 - m3, scale=1 / 255))

    # lighting: global gradient + optional soft shadow blob + colour cast
    yy, xx = np.mgrid[0:ch // 8, 0:cw // 8].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    g = (np.cos(a) * xx / (cw / 8) + np.sin(a) * yy / (ch / 8))
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    light = rng.uniform(0.55, 0.8) + rng.uniform(0.2, 0.45) * g
    if rng.random() < 0.6:
        blob = np.zeros_like(light)
        cx, cy = rng.uniform(0, cw / 8), rng.uniform(0, ch / 8)
        cv2.ellipse(blob, (int(cx), int(cy)), (int(rng.uniform(15, 45)), int(rng.uniform(25, 70))),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        blob = cv2.GaussianBlur(blob, (0, 0), 6)
        light *= 1 - rng.uniform(0.25, 0.45) * blob
    light = cv2.resize(light, (cw, ch), interpolation=cv2.INTER_LINEAR)
    cast = rng.uniform(0.9, 1.08, 3)
    lut_img = img.astype(np.float32) * light[..., None] * cast[None, None, :]
    img = np.clip(lut_img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    noise = rng.normal(0, rng.uniform(2, 6), img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 92))])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, page, quad, bg_kind


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--seed", type=int, default=381)
    ap.add_argument("--id-frac", type=float, default=0.3, help="fraction of ID cards vs pages")
    ap.add_argument("--thumb", type=float, default=0.0, help="fraction of photos with a thumb over one corner")
    ap.add_argument("--empty", type=int, default=0, help="extra photos of an empty desk (no document)")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    for sub in ("photos", "clean", "gt"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        kind = "id" if rng.random() < a.id_frac else "page"
        img, page, quad, bg_kind = render_photo(rng, kind)
        if rng.random() < a.thumb:  # a hand holding the page hides one corner
            c = quad[int(rng.integers(4))]
            cv2.ellipse(img, (int(c[0]), int(c[1])), (int(rng.uniform(55, 80)), int(rng.uniform(35, 50))),
                        float(rng.uniform(0, 180)), 0, 360, tuple(int(v) for v in rng.uniform([100, 140, 190], [140, 175, 230])),
                        -1, cv2.LINE_AA)
            kind = kind + "_thumb"
        name = f"{kind}_{i:03d}"
        cv2.imwrite(str(a.out / "photos" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(a.out / "clean" / f"{name}.png"), page)
        (a.out / "gt" / f"{name}.json").write_text(json.dumps(
            {"kind": kind, "background": bg_kind, "corners": quad.round(2).tolist()}))
    for j in range(a.empty):
        desk, bg_kind = make_background(rng, 1200, 1600)
        name = f"empty_{j:03d}"
        cv2.imwrite(str(a.out / "photos" / f"{name}.jpg"), desk, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (a.out / "gt" / f"{name}.json").write_text(json.dumps({"kind": "empty", "background": bg_kind, "corners": None}))
    print(f"wrote {a.n + a.empty} photos to {a.out}/photos (ground truth in {a.out}/gt)")


if __name__ == "__main__":
    main()
