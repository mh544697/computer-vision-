#!/usr/bin/env python3
"""Step 2 of the one-time setup: where the camera is, and where every bay is.

  python define_lot.py --camera out/camera.json --points data/day1/reference_points.json \\
                       --layout data/day1/layout.json --frame data/day1/first.jpg -o out/lot.json

Inputs
  camera.json   intrinsics from calibrate_camera.py
  points        >= 4 ground points you measured with a tape (painted-line corners are ideal)
                and where they are in the frame: {"points": [{"world": [x, y], "image": [u, v]}, ...]}
                Without "image" values and with a screen, you are asked to click them on --frame.
  layout        the bay rows in the same metres: origin, count, bay width/depth (and aisle areas)
Output
  lot.json      the camera pose (solvePnP from the ground points) + every bay; a check image
                with all bays drawn on --frame is written next to it. Look at it: the outlines
                must sit on the painted lines.

Without a calibration (e.g. an existing dataset), bays can instead be given as four image
corners each: {"bays": [{"id": "1", "image": [[u, v] x 4]}]} - see tools/pklot_to_lot.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from parking.camera import Camera, pose_from_ground_points
from parking.lot import Lot


def click_points(frame, world):
    """Ask the user to click each world point in turn (needs a screen)."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit("the reference points have no image positions and there is no screen to click them on: "
                         "add \"image\": [u, v] to each point in the JSON")
    clicked, win = [], "click the points in order (Esc = cancel)"

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicked.append([float(x), float(y)])
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    while len(clicked) < len(world):
        v = frame.copy()
        for p in clicked:
            cv2.circle(v, (int(p[0]), int(p[1])), 5, (0, 255, 0), -1)
        cv2.putText(v, f"click ground point {len(clicked) + 1}/{len(world)}: x={world[len(clicked)][0]} m, "
                       f"y={world[len(clicked)][1]} m", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(win, v)
        if cv2.waitKey(30) == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("cancelled")                # Esc, or the window closed with its X
    cv2.destroyWindow(win)
    return clicked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--points", type=Path, required=True)
    ap.add_argument("--layout", type=Path, required=True)
    ap.add_argument("--frame", type=Path, help="a frame from the parking camera (check image, clicking)")
    ap.add_argument("--ignore-distortion", action="store_true", help="pretend the lens has no distortion (ablation)")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/lot.json"))
    a = ap.parse_args(argv)
    cam = Camera.load(a.camera)
    if a.ignore_distortion:
        cam.dist = np.zeros(5)
    pts = json.loads(a.points.read_text())["points"]
    world = [p["world"] for p in pts]
    if len(world) < 4:
        raise SystemExit("need at least 4 reference points (6-8 spread over the lot is better)")
    frame = cv2.imread(str(a.frame)) if a.frame else None
    if a.frame and frame is None:
        raise SystemExit(f"cannot read {a.frame}")
    if any("image" not in p for p in pts):
        if frame is None:
            raise SystemExit("the reference points have no image positions: give --frame to click them")
        image = click_points(frame, world)
    else:
        image = [p["image"] for p in pts]
    if frame is not None:
        cam.size = (frame.shape[1], frame.shape[0])
    rvec, tvec, err = pose_from_ground_points(world, image, cam.K, cam.dist)
    cam.rvec, cam.tvec = rvec, tvec
    layout = json.loads(a.layout.read_text())
    lot = Lot(Lot.from_rows(layout["rows"]), cam, [tuple(x) for x in layout.get("aisles", [])])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if frame is not None:
        # keep the frame the bays were defined on: later frames are aligned to it (camera sway)
        ref_name = a.out.stem + "_reference.jpg"
        cv2.imwrite(str(a.out.parent / ref_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lot.reference = ref_name
    lot.save(a.out)
    c = cam.centre()
    print(f"camera at x={c[0]:.2f} m, y={c[1]:.2f} m, height {c[2]:.2f} m; "
          f"reference points reproject within {err.mean():.2f} px (worst {err.max():.2f} px)")
    if err.max() > 4:
        print("  WARNING: a reference point is more than 4 px off: a mis-measured or mis-clicked point?")
    if frame is not None:
        v = frame.copy()
        for b in lot.bays:
            o = lot.outline(b)
            cv2.polylines(v, [np.round(o).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
            m = o.mean(0)
            cv2.putText(v, b.id, (int(m[0]) - 10, int(m[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        for p in image:
            cv2.drawMarker(v, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
        chk = a.out.with_name(a.out.stem + "_check.jpg")
        cv2.imwrite(str(chk), v, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  check image -> {chk}")
    print(f"{len(lot.bays)} bays -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
