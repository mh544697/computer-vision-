#!/usr/bin/env python3
"""Render a hand-held walk past a museum wall with markers, with the true camera pose per frame.

  python tools/make_tour.py --seed 1 --out data/tour1                 # ~24 s at 30 fps
  python tools/make_tour.py --seed 2 --out data/tour2 --hard          # more shake, blur, grazing angles
  python tools/make_tour.py --calib --out data/calib                  # chessboard photos, same camera
  python tools/make_tour.py --assets samples/exhibits                 # exhibits.json + label image only

The wall holds five exhibits: four abstract paintings each with an ArUco marker (100 mm,
ids 3, 7, 12, 21) and a printed exhibit label (210 x 148 mm) recognised as an image marker.
The visitor walks along the wall (0.6-2.5 m away), stops in front of exhibits, steps close,
looks at some from a steep angle; hand shake, motion blur on fast pans, a passer-by who walks
through the picture, exposure changes, lens distortion, video compression.

Writes tour.mp4 and tour.json: camera poses (world -> camera), every marker's pose on the
wall, and per frame which markers are fully in view and unoccluded (the truth for detection).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar.camera import Camera  # noqa: E402

W, H = 1280, 720
MARGIN = 100
# each painting has its marker beside its lower right corner, like a museum caption
ARUCO = {3: (760.0, 1200.0), 7: (2010.0, 1150.0), 12: (3585.0, 1200.0), 21: (4760.0, 1150.0)}   # centre (x, y) mm
LABEL = {"name": "label_glass", "centre": (2450.0, 1250.0), "size": (210.0, 148.0)}               # a display case's label
PAINTINGS = [((350, 1400), 600, 450), ((1500, 1400), 800, 560), ((3150, 1400), 650, 500), ((4300, 1380), 700, 520)]


def tour_camera():
    """A phone-like camera: ~59 deg horizontal field of view, noticeable barrel distortion."""
    return Camera(np.array([[1120.0, 0, 646.0], [0, 1120.0, 352.0], [0, 0, 1]]), np.array([-0.12, 0.03, 0, 0, 0]), (W, H))


# ---- assets -------------------------------------------------------------------------------
def painting(rng, w_mm, h_mm, ppm=1.0):
    w, h = int(w_mm * ppm), int(h_mm * ppm)
    img = np.zeros((h, w, 3), np.float32) + rng.uniform(40, 200, 3)
    for _ in range(40):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.ellipse(img, c, (int(rng.uniform(10, w / 4)), int(rng.uniform(10, h / 4))), rng.uniform(0, 180), 0, 360,
                    tuple(float(v) for v in rng.uniform(0, 255, 3)), -1, cv2.LINE_AA)
    for _ in range(25):
        p = rng.uniform(0, 1, 4) * [w, h, w, h]
        cv2.line(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), tuple(float(v) for v in rng.uniform(0, 255, 3)),
                 int(rng.uniform(2, 10)), cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    frame = int(25 * ppm)
    return cv2.copyMakeBorder(np.clip(img, 0, 255).astype(np.uint8), frame, frame, frame, frame, cv2.BORDER_CONSTANT,
                              value=(30, 45, 70))


def aruco_tex(marker_id, size_mm=100.0, quiet_mm=15.0, ppm=4.0):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, marker_id, int(size_mm * ppm))
    q = int(quiet_mm * ppm)
    return cv2.cvtColor(cv2.copyMakeBorder(m, q, q, q, q, cv2.BORDER_CONSTANT, value=245), cv2.COLOR_GRAY2BGR)


def label_image(rng=None, ppm=4.0):
    """The printed exhibit label used as an image marker (enough texture for ORB)."""
    rng = rng or np.random.default_rng(42)
    w, h = int(LABEL["size"][0] * ppm), int(LABEL["size"][1] * ppm)
    img = np.full((h, w, 3), 238, np.uint8)
    cv2.rectangle(img, (0, 0), (w, 110), (60, 40, 120), -1)
    cv2.putText(img, "Ancient Egyptian Glass", (24, 72), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(["New Kingdom, c. 1350 BC", "Core-formed vessels for oils", "and perfumes. Gift of the",
                           "Faculty of Archaeology"]):
        cv2.putText(img, t, (24, 170 + 52 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 2, cv2.LINE_AA)
    # decorative frieze along the bottom: many corners for features
    for k in range(0, w, 36):
        pts = np.array([[k, h - 10], [k + 18, h - 70], [k + 36, h - 10]], np.int32)
        cv2.fillConvexPoly(img, pts, tuple(int(v) for v in rng.integers(30, 200, 3)))
        cv2.circle(img, (k + 18, h - 90), 9, tuple(int(v) for v in rng.integers(30, 200, 3)), -1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (60, 40, 120), 6)
    return img


def exhibits_json():
    cols = [(40, 110, 200), (60, 150, 60), (30, 90, 180), (150, 80, 40)]
    titles = [("Desert Light", ["Oil on canvas, 2019.", "The artist painted the same dune at noon for a year."]),
              ("Nile Delta, Aerial", ["Acrylic, 2021.", "Fields and canals reduced to colour and line."]),
              ("Cairo at Dusk", ["Mixed media, 2017.", "Look for the minarets hidden in the stripes."]),
              ("Red Sea Coral", ["Ink and pigment, 2022.", "Made with the Faculty of Marine Science."])]
    ex = {}
    for (mid, _), col, (t, lines) in zip(ARUCO.items(), cols, titles):
        ex[f"aruco:{mid}"] = {"title": t, "lines": lines, "colour": col, "size_mm": 100.0}
    ex[f"image:{LABEL['name']}"] = {"title": "Egyptian Glass", "lines": ["Core-formed vessels, c. 1350 BC.",
                                                                       "Scan the label for the full story."],
                                   "colour": (60, 40, 120), "image": f"{LABEL['name']}.png",
                                   "width_mm": LABEL["size"][0], "height_mm": LABEL["size"][1], "gap_mm": 20}
    return ex


# ---- scene geometry ----------------------------------------------------------------------
def objects(rng):
    """[(texture, world corners (4, 3) mm: TL, TR, BR, BL as printed, key or None)]."""
    out = []
    for (cx, cy), w, h in PAINTINGS:
        tex = painting(rng, w, h)
        fw, fh = w + 50, h + 50
        out.append((tex, np.array([[cx - fw / 2, cy + fh / 2, 0], [cx + fw / 2, cy + fh / 2, 0],
                                   [cx + fw / 2, cy - fh / 2, 0], [cx - fw / 2, cy - fh / 2, 0]]), None))
    marker_poses = {}
    for mid, (cx, cy) in ARUCO.items():
        ang = np.radians(rng.uniform(-3, 3))                 # hung slightly crooked
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        half = 50.0 + 15.0                                   # black square + quiet zone
        loc = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
        out.append((aruco_tex(mid), loc @ R.T + [cx, cy, 0], f"aruco:{mid}"))
        marker_poses[f"aruco:{mid}"] = (R, np.array([cx, cy, 0.0]))
    lw, lh = LABEL["size"]
    cx, cy = LABEL["centre"]
    out.append((label_image(), np.array([[cx - lw / 2, cy + lh / 2, 0], [cx + lw / 2, cy + lh / 2, 0],
                                         [cx + lw / 2, cy - lh / 2, 0], [cx - lw / 2, cy - lh / 2, 0]]),
                f"image:{LABEL['name']}"))
    marker_poses[f"image:{LABEL['name']}"] = (np.eye(3), np.array([cx, cy, 0.0]))
    return out, marker_poses


def wall_texture(rng, ppm=0.25, x0=-800, x1=5600, y0=-400, y1=2800):
    w, h = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    n = cv2.resize(rng.normal(0, 1, (h // 8 + 2, w // 8 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    tex = np.dstack([206 + 5 * n, 214 + 5 * n, 222 + 5 * n])
    floor_y = int((y1 - 0) * ppm)
    tex[floor_y:] = (70, 85, 105)                            # floor
    tex[floor_y - int(120 * ppm):floor_y] = (60, 60, 64)     # skirting board
    A = np.array([[1 / ppm, 0, x0], [0, -1 / ppm, y1], [0, 0, 1]])   # texture px -> wall mm (y up)
    return np.clip(tex, 0, 255).astype(np.uint8), A


def look_at(eye, target, up=(0, 1, 0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))                # image x to the right, image y down
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ eye


def trajectory(rng, fps, hard):
    """Key poses: walk to each exhibit, pause, look; some close-ups and steep angles."""
    keys = []
    t = 0.0
    stops = [ARUCO[3], ARUCO[7], LABEL["centre"], ARUCO[12], ARUCO[21]]
    for i, (mx, my) in enumerate(stops):
        dist = rng.uniform(700, 1400) if i % 2 == 0 else rng.uniform(1300, 2300)
        side = rng.uniform(-0.9, 0.9) * (1.6 if hard else 1.0)          # steep looks from the side
        eye = np.array([mx + side * dist * 0.6, rng.uniform(1450, 1650), dist])
        target = np.array([mx + rng.uniform(-80, 80), my + rng.uniform(40, 160), 0.0])
        keys.append((t, eye, target))
        dwell = rng.uniform(2.0, 3.2)
        t += dwell
        close = eye.copy()
        close[2] = rng.uniform(450, 700)                                 # step closer
        close[0] = mx + rng.uniform(-150, 150)
        keys.append((t, close, target))
        t += rng.uniform(1.0, 1.6)
        keys.append((t, close + [0, 0, 150], target))
        t += rng.uniform(1.4, 2.2)                                       # walk on (fast pan)
    n = int(t * fps)
    times = np.arange(n) / fps
    eyes, targets = [], []
    kt = np.array([k[0] for k in keys])
    for tt in times:
        j = int(np.clip(np.searchsorted(kt, tt) - 1, 0, len(keys) - 2))
        a = np.clip((tt - kt[j]) / max(kt[j + 1] - kt[j], 1e-6), 0, 1)
        a = 0.5 - 0.5 * np.cos(np.pi * a)                                # ease in/out
        eyes.append(keys[j][1] * (1 - a) + keys[j + 1][1] * a)
        targets.append(keys[j][2] * (1 - a) + keys[j + 1][2] * a)
    eyes, targets = np.array(eyes), np.array(targets)
    # head bob + hand shake (low-pass noise)
    shake = 6.0 if hard else 3.0
    for arr, amp in ((eyes, shake), (targets, shake * 4)):
        noise = rng.normal(0, 1, arr.shape)
        noise = cv2.GaussianBlur(noise.astype(np.float32), (1, 0), sigmaX=1, sigmaY=2.5 if not hard else 1.5)
        arr += amp * noise / (noise.std() + 1e-9)
    eyes[:, 1] += 15 * np.sin(2 * np.pi * 1.8 * times)
    return times, eyes, targets


def distortion_maps(cam):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.c_[xx.ravel(), yy.ravel()].reshape(-1, 1, 2)
    Kc = cam.K.copy()
    Kc[0, 2] += MARGIN
    Kc[1, 2] += MARGIN
    und = cv2.undistortPoints(pts, cam.K, cam.dist, R=None, P=Kc,
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-4)).reshape(H, W, 2)
    return und[..., 0].copy(), und[..., 1].copy(), Kc


def render(objs, wall, R, t, maps, rng, blur=(0.0, 0.0), occluder=None, gain=1.0):
    mx, my, Kc = maps
    cw, ch = W + 2 * MARGIN, H + 2 * MARGIN
    P = Kc @ np.c_[R, t]
    tex, A = wall
    Hw = Kc @ np.c_[R[:, :2], t] @ A
    img = cv2.warpPerspective(tex, Hw, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(200, 208, 216)).astype(np.float32)
    for otex, corners, _ in objs:
        q = (P @ np.c_[corners, np.ones(4)].T).T
        if np.any(q[:, 2] <= 50):
            continue
        q = q[:, :2] / q[:, 2:]
        if q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > cw or q[:, 1].min() > ch:
            continue
        h, w = otex.shape[:2]
        Ho = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q.astype(np.float32))
        warped = cv2.warpPerspective(otex, Ho, (cw, ch), flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Ho, (cw, ch), flags=cv2.INTER_LINEAR)
        a = (m.astype(np.float32) / 255)[..., None]
        img = img * (1 - a) + warped * a
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    L = np.hypot(*blur)
    if L > 1.5:                                            # motion blur along the image motion
        k = int(min(L, 31)) | 1
        ker = np.zeros((k, k), np.float32)
        ang = np.arctan2(blur[1], blur[0])
        c = k // 2
        cv2.line(ker, (int(c - np.cos(ang) * c), int(c - np.sin(ang) * c)), (int(c + np.cos(ang) * c),
                 int(c + np.sin(ang) * c)), 1.0, 1)
        out = cv2.filter2D(out, -1, ker / ker.sum())
    if occluder is not None:                               # a passer-by between camera and wall
        cx, cy, rx, ry = occluder
        cv2.ellipse(out, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (45, 50, 60), -1, cv2.LINE_AA)
        cv2.circle(out, (int(cx), int(cy - ry - rx * 0.5)), int(rx * 0.55), (70, 90, 120), -1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.15 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    out = out * vig[..., None] * gain + rng.normal(0, 2.5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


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
        Rb, _ = cv2.Rodrigues(np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)]))
        z = rng.uniform(0.6, 1.0)
        cx, cy = [(-0.3, -0.15), (0.3, -0.15), (0.3, 0.15), (-0.3, 0.15), (0, 0)][k % 5]
        tb = np.array([(cx + rng.uniform(-0.08, 0.08)) * z, (cy + rng.uniform(-0.05, 0.05)) * z, z]) \
            - Rb @ np.array([bw / ppm / 2, bh / ppm / 2, 0])
        Hb = Kc @ np.c_[Rb[:, :2], tb] @ np.array([[1 / ppm, 0, 0], [0, 1 / ppm, 0], [0, 0, 1]])
        bg = np.zeros((H + 2 * MARGIN, W + 2 * MARGIN, 3), np.float32) + rng.uniform(90, 170, 3)
        warped = cv2.warpPerspective(board, Hb, (bg.shape[1], bg.shape[0]))
        m = cv2.warpPerspective(np.ones(board.shape[:2], np.float32), Hb, (bg.shape[1], bg.shape[0]))[..., None]
        img = cv2.remap(warped * m + bg * (1 - m), mx, my, cv2.INTER_LINEAR)
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        ok, c = cv2.findChessboardCorners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (cols, rows))
        if ok and c.reshape(-1, 2).min() > 8 and c[..., 0].max() < W - 8 and c[..., 1].max() < H - 8:
            cv2.imwrite(str(out / f"calib_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            k += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--assets", type=Path, help="only write exhibits.json + the label image to this folder")
    ap.add_argument("--out", type=Path, default=Path("data/tour"))
    a = ap.parse_args(argv)
    cam = tour_camera()
    rng = np.random.default_rng(a.seed)
    if a.assets:
        a.assets.mkdir(parents=True, exist_ok=True)
        (a.assets / "exhibits.json").write_text(json.dumps(exhibits_json(), indent=1))
        cv2.imwrite(str(a.assets / f"{LABEL['name']}.png"), label_image())
        print(f"exhibits.json + {LABEL['name']}.png -> {a.assets}")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if a.calib:
        chessboard_photos(cam, rng, a.out)
        cam.save(a.out / "camera_true.json")
        print(f"chessboard photos -> {a.out}")
        return
    objs, mposes = objects(rng)
    wall = wall_texture(rng)
    maps = distortion_maps(cam)
    times, eyes, targets = trajectory(rng, a.fps, a.hard)
    n = len(times)
    # a passer-by crossing the picture for ~2 s, twice
    occl = {}
    for start in rng.choice(np.arange(int(n * 0.15), int(n * 0.85)), 2, replace=False):
        dur = int(rng.uniform(1.5, 2.5) * a.fps)
        direction = rng.choice([-1, 1])
        for k in range(dur):
            x = (-150 + (W + 300) * k / dur) if direction > 0 else (W + 150 - (W + 300) * k / dur)
            occl[int(start) + k] = (x, H * 0.62, 95, 230)
    vw = cv2.VideoWriter(str(a.out / "tour.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    poses, vis = [], []
    prev_c = None
    gain = 1.0
    for i in range(n):
        R, t = look_at(eyes[i], targets[i])
        c = (cam.K @ (R @ targets[i] + t))
        c = c[:2] / c[2]
        blur = (0.0, 0.0) if prev_c is None else tuple((c - prev_c) * (2.2 if a.hard else 1.0))
        # image motion of the wall point the camera looks at, from the camera's own movement
        if i:
            Rp, tp = look_at(eyes[i - 1], targets[i - 1])
            cp = cam.K @ (Rp @ targets[i] + tp)
            blur = tuple((c - cp[:2] / cp[2]) * (2.2 if a.hard else 1.0) * 0.5)
        prev_c = c
        gain = float(np.clip(gain + rng.normal(0, 0.01), 0.75, 1.15))
        frame = render(objs, wall, R, t, maps, rng, blur, occl.get(i), gain)
        vw.write(frame)
        rvec = cv2.Rodrigues(R)[0].ravel()
        poses.append({"rvec": rvec.round(6).tolist(), "tvec": t.round(3).tolist()})
        # truth for detection: marker's four corners inside the frame, not behind the passer-by, facing us
        v = {}
        for key, (Rm, cm) in mposes.items():
            if key.startswith("aruco:"):
                loc = np.array([[-50, 50, 0], [50, 50, 0], [50, -50, 0], [-50, -50, 0]], float)
            else:
                lw, lh = LABEL["size"]
                loc = np.array([[-lw / 2, lh / 2, 0], [lw / 2, lh / 2, 0], [lw / 2, -lh / 2, 0], [-lw / 2, -lh / 2, 0]])
            pw = loc @ Rm.T + cm
            q, _ = cv2.projectPoints(pw.reshape(-1, 1, 3), rvec, t, cam.K, cam.dist)
            q = q.reshape(-1, 2)
            inside = bool(np.all((q[:, 0] > 2) & (q[:, 0] < W - 2) & (q[:, 1] > 2) & (q[:, 1] < H - 2)))
            cam_c = -R.T @ t
            view = np.degrees(np.arccos(np.clip((cam_c - cm)[2] / np.linalg.norm(cam_c - cm), -1, 1)))
            hidden = False
            if i in occl and inside:
                ox, oy, rx, ry = occl[i]
                hidden = bool(np.any(((q[:, 0] - ox) / rx) ** 2 + ((q[:, 1] - oy) / ry) ** 2 < 1.0))
            side = float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))
            v[key] = {"in_view": inside, "occluded": hidden, "view_angle_deg": round(float(view), 1),
                      "distance_mm": round(float(np.linalg.norm(cam_c - cm)), 1), "side_px": round(side, 1)}
        vis.append(v)
    vw.release()
    cam.save(a.out / "camera_true.json")
    (a.out / "tour.json").write_text(json.dumps({
        "fps": a.fps, "frames": n, "camera_poses": poses, "visibility": vis, "occluded_frames": sorted(occl),
        "markers": {k: {"R": Rm.round(6).tolist(), "t": cm.tolist()} for k, (Rm, cm) in mposes.items()}}))
    (a.out / "exhibits.json").write_text(json.dumps(exhibits_json(), indent=1))
    cv2.imwrite(str(a.out / f"{LABEL['name']}.png"), label_image())
    print(f"{n} frames ({n / a.fps:.1f} s) -> {a.out}/tour.mp4")


if __name__ == "__main__":
    main()
