#!/usr/bin/env python3
"""Use the public PKLot dataset (real car parks, ~12k labelled photos) with this project.

  python tools/pklot_to_lot.py PKLot/UFPR04/Sunny/2012-12-07 -o data/pklot_ufpr04_1207

PKLot ships one XML per photo: every parking space as a polygon ("contour") or rotated
rectangle, with occupied="0|1". One camera view keeps the same spaces, so this writes
  lot.json     the spaces as image quads (no calibration needed; no roof-height sampling)
  day.json     "occupied" strings per photo, in photo order (+ start hour from the file names)
  frames/      links to the photos in time order (copies on Windows without symlink rights)
Then, for example:
  python train.py data/pklot_ufpr04_1207/frames --truth data/pklot_ufpr04_1207/day.json \\
                  --lot data/pklot_ufpr04_1207/lot.json -o models/pklot.json
  python parking_monitor.py data/pklot_ufpr04_1208/frames --lot ... --model models/pklot.json \\
                  --truth data/pklot_ufpr04_1208/day.json -o out/pklot
Spaces whose label is missing in a photo are written as 0 and counted in the report.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking.lot import Bay, Lot  # noqa: E402


def space_quad(sp):
    """4 image corners of a PKLot space, ordered so the first side is the short one (bay width)."""
    pts = [(float(p.get("x")), float(p.get("y"))) for p in sp.findall("./contour/point")]
    if len(pts) >= 4:
        box = cv2.boxPoints(cv2.minAreaRect(np.float32(pts))) if len(pts) != 4 else np.float32(pts)
    else:
        r = sp.find("rotatedRect")
        c, s, ang = r.find("center"), r.find("size"), r.find("angle")
        box = cv2.boxPoints(((float(c.get("x")), float(c.get("y"))), (float(s.get("w")), float(s.get("h"))),
                             float(ang.get("d"))))
    q = np.array(box, float)
    # convex order around the centre, then rotate so side 0-1 is the shorter one
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    return q


def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    spaces = {}
    for sp in root.findall("space"):
        occ = sp.get("occupied")
        spaces[sp.get("id")] = (space_quad(sp), None if occ is None else int(occ))
    return spaces


def hour_from_name(name):
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})_(\d{2})_(\d{2})", name)
    return None if not m else int(m.group(4)) + int(m.group(5)) / 60 + int(m.group(6)) / 3600


def place_frame(src, dst):
    """Link a PKLot photo into frames/ without copying it when the OS allows.

    Windows refuses symlinks without admin rights or Developer Mode, so fall back to a hard link
    (same drive) and finally to a plain copy."""
    try:
        os.symlink(src, dst)
        return
    except (OSError, NotImplementedError):
        pass
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="PKLot day folder with .jpg + .xml pairs")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    pairs = sorted((p, p.with_suffix(".xml")) for p in a.folder.glob("*.jpg") if p.with_suffix(".xml").exists())
    if not pairs:
        raise SystemExit(f"no .jpg + .xml pairs in {a.folder}")
    first = parse(pairs[0][1])
    ids = sorted(first, key=lambda k: int(k) if k.isdigit() else k)
    lot = Lot([Bay(k, image=first[k][0]) for k in ids])
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    lot.save(a.out / "lot.json")
    occ, missing = [], 0
    for i, (img, xml) in enumerate(pairs):
        sp = parse(xml)
        row = ""
        for k in ids:
            v = sp.get(k, (None, None))[1]
            missing += v is None
            row += str(v or 0)
        occ.append(row)
        link = a.out / "frames" / f"{i:05d}{img.suffix}"
        if not link.exists():
            place_frame(img.resolve(), link)
    hours = [hour_from_name(p.name) for p, _ in pairs]
    gaps = np.diff([h for h in hours if h is not None]) * 3600
    meta = {"start_hour": hours[0] or 0.0, "interval_s": round(float(np.median(gaps)), 1) if len(gaps) else 300.0,
            "bays": ids, "occupied": occ, "source": str(a.folder), "photo_hours": hours}
    (a.out / "day.json").write_text(json.dumps(meta))
    (a.out / "frames" / "clip.json").write_text(json.dumps({"start_hour": meta["start_hour"],
                                                            "interval_s": meta["interval_s"]}))
    print(f"{len(pairs)} photos, {len(ids)} spaces, {missing} missing labels (written as free) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
