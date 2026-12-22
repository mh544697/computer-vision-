#!/usr/bin/env python3
"""Court photo -> top-down tactical view (+ players projected onto it).

  python topdown.py photo.jpg --court futsal                     # auto: lines -> homography
  python topdown.py photo.jpg --court basketball --click         # then click players' feet
  python topdown.py photo.jpg --court futsal --points "412,530;700,488" --teams "A,B"
  python topdown.py photo.jpg --court futsal --length 36 --width 18   # your campus court's size
  python topdown.py photo.jpg --court futsal --manual            # click known landmarks instead

Outputs (in -o, default out/): <name>_overlay.jpg (template drawn on the photo),
<name>_topdown.jpg (photo warped to the court plane), <name>_tactical.png
(clean diagram with players), <name>_homography.json.

Only points ON THE FLOOR map correctly: click where a player's feet touch the
ground, not the head (anything above the floor is stretched by the warp).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from court.register import draw_template, register
from court.templates import COURTS, Court

TEAM_COL = {"A": (40, 40, 220), "B": (220, 120, 30), "R": (30, 200, 230), "ball": (255, 255, 255)}


def canvas_transform(court: Court, ppm=30.0, margin=2.0):
    """Court metres -> diagram pixels."""
    L, W = court.length / 2 + margin, court.width / 2 + margin
    S = np.array([[ppm, 0, ppm * L], [0, ppm, ppm * W], [0, 0, 1]])
    return S, (int(2 * L * ppm), int(2 * W * ppm))


def to_court(H, pts):
    q = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(pts))] @ np.linalg.inv(H).T
    return q[:, :2] / q[:, 2:]


def tactical(court: Court, players, ppm=30.0):
    S, (w, h) = canvas_transform(court, ppm)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (70, 120, 60) if court.name == "futsal" else (80, 140, 200)
    line = draw_template(S, court, (h, w), thickness=2)
    img[line > 0] = (245, 245, 245)
    for x, y in court.spots:
        p = S @ [x, y, 1]
        cv2.circle(img, (int(p[0]), int(p[1])), 3, (245, 245, 245), -1, cv2.LINE_AA)
    for k, (xy, team) in enumerate(players):
        p = S @ [xy[0], xy[1], 1]
        c = (int(p[0]), int(p[1]))
        col = TEAM_COL.get(team, (200, 0, 200))
        r = 6 if team == "ball" else 11
        cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
        cv2.circle(img, c, r, (20, 20, 20), 2, cv2.LINE_AA)
        if team != "ball":
            cv2.putText(img, str(k + 1), (c[0] - 6, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{court.name} {court.length:g} x {court.width:g} m   (camera side at the bottom)", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def display_available() -> bool:
    """A window needs a screen. On Linux without one (Colab, SSH, a lab server) OpenCV's
    window backend aborts the whole process instead of raising an error, so don't try.
    COURT_NO_WINDOW=1 forces "no screen" on any system."""
    if os.environ.get("COURT_NO_WINDOW") == "1":
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def click_points(img, title, labels=None):
    """Interactive clicking. Left = team A, right = team B, middle = ball. Enter/Esc to finish.
    With `labels`, asks for one named point at a time ('s' skips a point)."""
    pts, teams = [], []
    s = min(1.0, 1400 / img.shape[1])
    view = cv2.resize(img, None, fx=s, fy=s)
    state = {"i": 0}

    def on_mouse(ev, x, y, flags, _):
        team = {cv2.EVENT_LBUTTONDOWN: "A", cv2.EVENT_RBUTTONDOWN: "B", cv2.EVENT_MBUTTONDOWN: "ball"}.get(ev)
        if team:
            pts.append((x / s, y / s))
            teams.append(team if labels is None else labels[state["i"]])
            state["i"] += 1

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        v = view.copy()
        for (x, y), t in zip(pts, teams):
            cv2.circle(v, (int(x * s), int(y * s)), 6, TEAM_COL.get(t, (0, 255, 0)), -1)
        msg = (f"click: {labels[state['i']]}  (s = skip, Enter = done)" if labels and state["i"] < len(labels)
               else "left: team A, right: team B, middle: ball  -  Enter when done")
        cv2.putText(v, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(v, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(title, v)
        k = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:   # closed with the window's X = done
            return pts, teams
        if k in (13, 10, 27) or (labels and state["i"] >= len(labels)):
            break
        if k == ord("s") and labels:
            state["i"] += 1
    cv2.destroyWindow(title)
    return pts, teams


def manual_homography(img, court: Court, landmarks: str | None):
    """Homography from >= 4 clicked/typed court landmarks (fallback when lines fail)."""
    names = list(court.keypoints)
    if landmarks:
        src, dst = [], []
        for item in landmarks.split(";"):
            name, xy = item.split("=")
            x, y = (float(v) for v in xy.split(","))
            src.append(court.keypoints[name.strip()])
            dst.append((x, y))
    else:
        dst, labels = click_points(img, "Click each landmark (s = not visible)", names)
        src = [court.keypoints[n] for n in labels]
    if len(src) < 4:
        raise SystemExit("need at least 4 landmarks")
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--court", choices=list(COURTS), default="futsal")
    ap.add_argument("--length", type=float, help="court length in metres (default: official size)")
    ap.add_argument("--width", type=float, help="court width in metres")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--click", action="store_true", help="click players' feet (needs a display)")
    ap.add_argument("--points", help='feet of players in the photo: "x,y;x,y;..."')
    ap.add_argument("--teams", help='team per point: "A,B,A,ball,..." (default all A)')
    ap.add_argument("--manual", action="store_true", help="click known landmarks instead of automatic lines")
    ap.add_argument("--landmarks", help='manual without a display: "centre=640,360;corner_near_left=12,700;..."')
    a = ap.parse_args(argv)

    img = cv2.imread(str(a.photo))
    if img is None:
        ap.error(f"cannot read {a.photo}")
    kw = {}
    if a.length:
        kw["length"] = a.length
    if a.width:
        kw["width"] = a.width
    court = COURTS[a.court](**kw)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.photo.stem

    if (a.click or (a.manual and not a.landmarks)) and not display_available():
        ap.error("--click and --manual need a screen (no display found). Use --points \"x,y;...\" for players, "
                 "or --landmarks \"name=x,y;...\" for the manual fit.")
    if a.manual or a.landmarks:
        H = manual_homography(img, court, a.landmarks)
        conf, how = None, "manual landmarks"
    else:
        fit = register(img, court)
        if fit is None:
            print("could not find enough court lines: try --manual (click 4+ landmarks), or check --court/--length/--width")
            return 1
        H, conf, how = fit.H, fit.score, f"automatic ({len(fit.lines)} lines, {fit.n_hypotheses} hypotheses)"
        print(f"court found: {how}, confidence {conf:.2f}")
        if conf < 0.5:
            print("  WARNING: low confidence - check the overlay; if the drawn lines miss the court, rerun with --manual")

    overlay = img.copy()
    T = draw_template(H, court, img.shape, thickness=2)
    overlay[cv2.dilate(T, np.ones((2, 2), np.uint8)) > 0] = (255, 0, 255)
    S, (w, h) = canvas_transform(court)
    top = cv2.warpPerspective(img, S @ np.linalg.inv(H), (w, h), flags=cv2.INTER_LINEAR)

    players = []
    if a.click:
        pts, teams = click_points(img, "Click players' FEET")
        players = list(zip(to_court(H, pts).tolist(), teams)) if pts else []
    elif a.points:
        pts = [tuple(float(v) for v in p.split(",")) for p in a.points.split(";") if p.strip()]
        teams = a.teams.split(",") if a.teams else ["A"] * len(pts)
        players = list(zip(to_court(H, pts).tolist(), teams))
        for (x, y), t in zip(pts, teams):
            cv2.circle(overlay, (int(x), int(y)), 7, TEAM_COL.get(t, (0, 255, 0)), -1, cv2.LINE_AA)
    for (xy, t) in players:
        print(f"  {t:5s} at x = {xy[0]:+6.2f} m, y = {xy[1]:+6.2f} m (from the centre spot; +y = camera side)")

    cv2.imwrite(str(a.out / f"{stem}_overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(a.out / f"{stem}_topdown.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(a.out / f"{stem}_tactical.png"), tactical(court, players))
    (a.out / f"{stem}_homography.json").write_text(json.dumps({
        "court": court.name, "length_m": court.length, "width_m": court.width, "method": how,
        "confidence": conf, "H_court_m_to_image_px": np.asarray(H).tolist(),
        "players": [{"team": t, "x_m": round(xy[0], 3), "y_m": round(xy[1], 3)} for xy, t in players]}, indent=2))
    print(f"-> {a.out}/{stem}_overlay.jpg, _topdown.jpg, _tactical.png, _homography.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
