#!/usr/bin/env python3
"""Render broadcast-style photos of a futsal or basketball court with exact geometry.

A top-down court (floor colour or wood planks, painted key, 8 cm / 5 cm white
lines, scuffs, light glare) is viewed by a pinhole camera placed in the stands
on the near side: 5-12 m up, at a random spot along the court, aimed at a
random point, 40-75 degree field of view (some views show only part of the
court). Players are drawn standing on the floor (true 3D height, so only their
feet obey the floor homography) with shadows, plus a crowd and walls around.

  python tools/make_court_views.py --court futsal --n 30 --out data/futsal
  python tools/make_court_views.py --court basketball --n 30 --out data/basketball

Writes photos/*.jpg and gt/*.json (true court->image homography, player feet).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court.templates import COURTS  # noqa: E402

PPM = 40.0      # canvas px per metre
MARGIN = 8.0    # floor beyond the lines (m)
IMG = (1280, 720)


def floor_canvas(court, rng):
    L, W = court.length / 2 + MARGIN, court.width / 2 + MARGIN
    w, h = int(2 * L * PPM), int(2 * W * PPM)
    if court.name == "basketball":
        plank = np.zeros((h, w, 3), np.float32)
        base = np.array([80, 140, 200], np.float32) * rng.uniform(0.85, 1.05)
        rows = np.arange(h) // int(0.12 * PPM)
        tone = rng.normal(0, 1, rows.max() + 1)[rows]
        plank[:] = base * (1 + 0.06 * tone[:, None, None])
        grain = cv2.GaussianBlur(rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32), (0, 0), sigmaX=8, sigmaY=1)
        plank *= 1 + 0.05 * cv2.resize(grain, (w, h))[..., None]
        img = plank
    else:
        colour = np.array(rng.choice([[150, 90, 40], [60, 120, 60], [40, 90, 190], [140, 110, 60]]), np.float32)
        img = np.zeros((h, w, 3), np.float32) + colour
        out_col = colour * rng.uniform(0.6, 0.8)
        n = cv2.resize(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (w, h))
        img *= 1 + 0.04 * n[..., None]
        inner = np.zeros((h, w), np.uint8)
        cv2.rectangle(inner, (int(MARGIN * PPM), int(MARGIN * PPM)), (w - int(MARGIN * PPM), h - int(MARGIN * PPM)), 255, -1)
        img = np.where(inner[..., None] > 0, img, out_col * (1 + 0.04 * n[..., None]))
    P = lambda x, y: (int(round((x + L) * PPM * 8)), int(round((y + W) * PPM * 8)))  # noqa: E731  (8x subpixel)
    lw = int(round((0.08 if court.name == "futsal" else 0.05) * PPM))
    if court.name == "basketball":  # painted keys
        paint = tuple(float(v) for v in rng.choice([[60, 40, 160], [140, 80, 30], [50, 110, 60]]))
        for s in (-1, 1):
            bx = s * court.length / 2
            pts = np.array([P(bx, -2.45), P(bx - s * 5.8, -2.45), P(bx - s * 5.8, 2.45), P(bx, 2.45)])
            cv2.fillPoly(img, [pts], paint, cv2.LINE_AA, shift=3)
    white = (235, 240, 240)
    for x1, y1, x2, y2 in court.segments:
        cv2.line(img, P(x1, y1), P(x2, y2), white, lw, cv2.LINE_AA, shift=3)
    for cx, cy, r, a0, a1 in court.arcs:
        cv2.ellipse(img, P(cx, cy), (int(r * PPM * 8), int(r * PPM * 8)), 0, a0, a1, white, lw, cv2.LINE_AA, shift=3)
    for x, y in court.spots:
        cv2.circle(img, P(x, y), int(0.1 * PPM * 8), white, -1, cv2.LINE_AA, shift=3)
    # scuffs and tape marks: short bright and dark strokes, realistic distractors
    for _ in range(40):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.uniform(0, np.pi)
        l = rng.uniform(5, 40)
        c = (img[int(min(y, h - 1)), int(min(x, w - 1))] * rng.choice([0.7, 1.25])).tolist()
        cv2.line(img, (int(x), int(y)), (int(x + l * np.cos(a)), int(y + l * np.sin(a))), c, rng.integers(1, 4), cv2.LINE_AA)
    return np.clip(img, 0, 255), (L, W)


def to_world(x, y, z=0.0):
    """Template (x along the court, y toward the near touchline) -> right-handed world
    (x east, y north, z up) with the camera standing south of the court."""
    return np.array([x, -y, z], float)


def camera(court, rng, zoom=False):
    """Random camera in the stands on the near (south) side.

    Default: a wide shot that shows (most of) the court, like a phone or fixed
    camera in the stands. zoom=True: a tighter broadcast-style shot of one area.
    Returns K, R, t, centre (world coordinates)."""
    W2 = court.width / 2
    C = to_world(rng.uniform(-0.25, 0.25) * court.length, W2 + rng.uniform(5, 14), rng.uniform(7, 15))
    if zoom:
        target = to_world(rng.choice([-1, 1]) * rng.uniform(0.1, 0.3) * court.length, rng.uniform(-0.15, 0.1) * court.width)
    else:
        target = to_world(rng.uniform(-0.08, 0.08) * court.length, rng.uniform(-0.12, 0.05) * court.width)
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    roll = np.radians(rng.normal(0, 1.5))
    R = np.vstack([np.cos(roll) * right + np.sin(roll) * down, -np.sin(roll) * right + np.cos(roll) * down, fwd])
    t = -R @ C
    # focal length: make the court span a chosen fraction of the image width
    L2 = court.length / 2
    corners = np.array([to_world(x, y) for x in (-L2, L2) for y in (-W2, W2)]) @ R.T + t
    xs = corners[:, 0] / corners[:, 2]
    span = rng.uniform(1.6, 3.0) if zoom else rng.uniform(0.8, 1.1)
    f = span * IMG[0] / max(1e-6, np.ptp(xs))
    K = np.array([[f, 0, IMG[0] / 2], [0, f, IMG[1] / 2], [0, 0, 1]])
    return K, R, t, C


def project(K, R, t, X):
    X = np.atleast_2d(X)
    pc = X @ R.T + t
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def court_to_image_H(K, R, t):
    # template (x, y) -> world (x, -y, 0) -> image
    return K @ np.c_[R[:, 0], -R[:, 1], t]


def render(court, rng, n_players=11, zoom=False):
    canvas, (L, W) = floor_canvas(court, rng)
    K, R, t, C = camera(court, rng, zoom)
    H = court_to_image_H(K, R, t)
    H /= H[2, 2]
    T = np.array([[1 / PPM, 0, -L], [0, 1 / PPM, -W], [0, 0, 1]])  # canvas px -> court metres
    Hc = H @ T
    w, h = IMG
    # background: walls + crowd (drawn first, floor warped over it)
    bg = np.zeros((h, w, 3), np.float32)
    bg[:] = np.array([70, 70, 80]) * rng.uniform(0.6, 1.2)
    crowd = cv2.resize(rng.uniform(0, 255, (h // 6, w // 6, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    bg = 0.55 * bg + 0.45 * cv2.GaussianBlur(crowd, (0, 0), 1.5)
    # anti-aliased warp: blur the canvas a little, render at 2x and average down,
    # otherwise thin far-away lines fall between samples and vanish
    S = np.diag([2.0, 2.0, 1.0])
    src = cv2.GaussianBlur(canvas.astype(np.float32), (0, 0), 1.2)
    floor = cv2.resize(cv2.warpPerspective(src, S @ Hc, (2 * w, 2 * h), flags=cv2.INTER_LINEAR), (w, h),
                       interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.warpPerspective(np.ones(canvas.shape[:2], np.float32), S @ Hc, (2 * w, 2 * h)), (w, h),
                   interpolation=cv2.INTER_AREA)
    # only where the floor is in front of the camera
    img = floor * m[..., None] + bg * (1 - m[..., None])
    # lights: glare blobs on the floor
    for _ in range(int(rng.integers(1, 4))):
        g = np.zeros((h // 4, w // 4), np.float32)
        cv2.ellipse(g, (int(rng.uniform(0, w / 4)), int(rng.uniform(h / 8, h / 4))),
                    (int(rng.uniform(10, 40)), int(rng.uniform(4, 12))), 0, 0, 360, 1.0, -1)
        g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 6), (w, h))
        img += (rng.uniform(40, 90) * g * m)[..., None]
    # players: stand on the floor, drawn far-to-near
    teams = [np.array(rng.choice([[30, 30, 200], [200, 60, 30], [30, 160, 230], [240, 240, 240], [40, 40, 40]]), float)
             for _ in range(2)]
    players = []
    for k in range(n_players):
        x = rng.uniform(-0.48, 0.48) * court.length
        y = rng.uniform(-0.48, 0.48) * court.width
        players.append((x, y, k % 2 if k < n_players - 1 else 2))
    depth = [project(K, R, t, [to_world(p[0], p[1])])[1][0] for p in players]
    feet = []
    for (x, y, team), z in sorted(zip(players, depth), key=lambda a: -a[1]):
        if z <= 0.5:
            continue
        (fu, fv) = project(K, R, t, [to_world(x, y)])[0][0]
        (hu, hv) = project(K, R, t, [to_world(x, y, 1.8)])[0][0]
        hgt = fv - hv
        if hgt < 4:
            continue
        wid = 0.28 * hgt
        cv2.ellipse(img, (int(fu), int(fv)), (int(0.45 * wid), int(0.12 * wid)), 0, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
        col = teams[team] if team < 2 else np.array([20, 230, 230], float)
        cv2.rectangle(img, (int(fu - wid / 2), int(hv + 0.18 * hgt)), (int(fu + wid / 2), int(hv + 0.55 * hgt)), col.tolist(), -1)
        cv2.rectangle(img, (int(fu - wid / 2.3), int(hv + 0.55 * hgt)), (int(fu + wid / 2.3), int(fv)), (40, 40, 40), -1)
        cv2.circle(img, (int(fu), int(hv + 0.09 * hgt)), max(2, int(0.09 * hgt)), (90, 130, 170), -1, cv2.LINE_AA)
        feet.append({"court_xy": [round(x, 3), round(y, 3)], "image_xy": [round(float(fu), 2), round(float(fv), 2)],
                     "team": int(team)})
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vign = 1 - 0.25 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
    img = img * vign[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.1))
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(78, 92))])
    gt = {"court": court.name, "length": court.length, "width": court.width, "H_court_to_image": H.tolist(),
          "camera_centre": C.round(3).tolist(), "players": feet}
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), gt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--court", choices=list(COURTS), default="futsal")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("data/futsal"))
    ap.add_argument("--zoom", action="store_true", help="tight shots of one area instead of wide shots")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    court = COURTS[a.court]()
    (a.out / "photos").mkdir(parents=True, exist_ok=True)
    (a.out / "gt").mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        img, gt = render(court, rng, zoom=a.zoom)
        cv2.imwrite(str(a.out / "photos" / f"view_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (a.out / "gt" / f"view_{i:03d}.json").write_text(json.dumps(gt))
    print(f"wrote {a.n} {a.court} views to {a.out}/photos")


if __name__ == "__main__":
    main()
