#!/usr/bin/env python3
"""Measure every tomato or date in phone photos taken next to an ID-1 card.

  python size_produce.py samples/photos/tomato_000.jpg --kind tomato --camera samples/camera.json
  python size_produce.py --folder photos/ --kind date --camera out/camera.json -o out/dates

For each photo: <name>_sized.jpg (outline, fitted ellipsoid outline in green, size, grade,
ripeness) and <name>.json; for the batch: fruit.csv (one row per fruit) and summary.png
(size histogram per grade, counts per ripeness stage).

Without --camera the photo's own metadata is not used: a generic phone camera (focal length
~1.2 x image width, no distortion) is assumed and the sizes are less accurate - calibrate.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from produce.geometry import Camera
from produce.measure import HRATIO
from produce.ripeness import Ripeness
from produce.sizer import GRADES, measure_photo

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STAGE_COL = {"green": (60, 170, 60), "turning": (40, 190, 230), "light_red": (90, 120, 240), "red": (40, 40, 220),
             "khalal": (40, 210, 240), "rutab": (40, 120, 200), "tamar": (40, 70, 120)}


def annotate(img, res, kind):
    out = img.copy()
    t = max(2, img.shape[1] // 800)
    if res.card is not None:
        cv2.polylines(out, [np.round(res.card).astype(np.int32)], True, (255, 0, 255), t, cv2.LINE_AA)
    for f in res.fruits:
        col = STAGE_COL.get(f.stage, (255, 255, 255))
        cv2.polylines(out, [np.round(f.outline_px).astype(np.int32)], True, col, t, cv2.LINE_AA)
        if f.fitted_px is not None:
            cv2.polylines(out, [np.round(f.fitted_px).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
        x, y = int(f.centroid[0]), int(f.centroid[1])
        lines = [f"{f.length_mm:.1f} x {f.width_mm:.1f} mm", f"{f.grade}  ~{f.weight_g:.0f} g"]
        if f.stage:
            lines.append(f.stage + ("" if (f.stage_margin or 1) > 0.3 else "?"))
        if f.flags:
            lines.append("check")
        for i, s in enumerate(lines):
            org = (x - 70 * t // 2, y - 10 * t + i * 16 * t)
            cv2.putText(out, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), 3 * t, cv2.LINE_AA)
            cv2.putText(out, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (255, 255, 255), t, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 30 * t), (25, 25, 25), -1)
    cv2.putText(out, f"{len(res.fruits)} {kind}{'es' if kind == 'tomato' else 's'}   card fit {res.card_error_px:.2f} px",
                (10, 21 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (255, 255, 255), t, cv2.LINE_AA)
    return out


def summary_chart(path, rows, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = np.array([r["length_mm"] for r in rows])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    edges = [0] + [ub for ub, _ in GRADES[kind][:-1]] + [max(L.max() + 5, GRADES[kind][-2][0] + 10)]
    a1.hist(L, bins=30, color="#c0392b", alpha=0.85)
    for e in edges[1:-1]:
        a1.axvline(e, color="#555", lw=0.8, ls="--")
    a1.set_xlabel("length (mm)")
    a1.set_ylabel("fruit")
    a1.set_title(f"{len(L)} {kind}{'es' if kind == 'tomato' else 's'}: size (dashed = grade limits)")
    stages = {}
    for r in rows:
        stages[r["stage"] or "?"] = stages.get(r["stage"] or "?", 0) + 1
    a2.bar(list(stages), list(stages.values()), color=[np.array(STAGE_COL.get(s, (128, 128, 128))[::-1]) / 255 for s in stages])
    a2.set_title("ripeness")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--kind", choices=sorted(HRATIO), required=True)
    ap.add_argument("--camera", type=Path, help="camera.json from calibrate_camera.py")
    ap.add_argument("--ripeness", type=Path, default=Path("models/ripeness.json"))
    ap.add_argument("--height-ratio", type=float, help=f"fruit height / width (default {HRATIO})")
    ap.add_argument("--naive", action="store_true", help="plane back-projection only (no ellipsoid fit)")
    ap.add_argument("--no-grabcut", action="store_true")
    ap.add_argument("--reference", choices=["card", "aruco"], default="card")
    ap.add_argument("--marker-mm", type=float, default=40.0, help="printed ArUco marker side (black square), mm")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/sized"))
    a = ap.parse_args(argv)
    paths = list(a.photos)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        ap.error("give photos or --folder")
    rip = Ripeness.load(a.ripeness) if a.ripeness and a.ripeness.exists() else None
    a.out.mkdir(parents=True, exist_ok=True)
    rows, failed, used = [], [], set()
    cam_fixed = Camera.load(a.camera) if a.camera else None
    if cam_fixed is None:
        print("note: no --camera: assuming a generic phone lens; calibrate for accurate sizes")
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: cannot read, skipped")
            failed.append(p.name)
            continue
        h, w = img.shape[:2]
        cam = cam_fixed or Camera(np.array([[1.2 * w, 0, w / 2], [0, 1.2 * w, h / 2], [0, 0, 1]]), np.zeros(5), (w, h))
        if cam_fixed is not None and tuple(cam_fixed.size) != (w, h):
            print(f"{p.name}: {w}x{h} but the camera was calibrated at {cam_fixed.size[0]}x{cam_fixed.size[1]}: skipped")
            failed.append(p.name)
            continue
        try:
            res = measure_photo(img, cam, a.kind, rip, use_grabcut=not a.no_grabcut, use_fit=not a.naive,
                                hratio=a.height_ratio, reference=a.reference, marker_mm=a.marker_mm)
        except RuntimeError as e:
            print(f"{p.name}: {e}")
            failed.append(p.name)
            continue
        stem = p.stem
        while stem in used:
            stem += "_"
        used.add(stem)
        cv2.imwrite(str(a.out / f"{stem}_sized.jpg"), annotate(img, res, a.kind), [cv2.IMWRITE_JPEG_QUALITY, 90])
        items = []
        for f in res.fruits:
            r = {"photo": p.name, "fruit": f.label, "length_mm": round(f.length_mm, 2), "width_mm": round(f.width_mm, 2),
                 "height_mm": round(f.height_mm, 2), "grade": f.grade, "stage": f.stage, "volume_cm3": round(f.volume_cm3, 1),
                 "weight_g": round(f.weight_g, 1), "naive_length_mm": round(f.naive_length_mm, 2),
                 "fit_rms_px": round(f.fit_rms_px, 2), "flags": "; ".join(f.flags)}
            items.append(r)
            rows.append(r)
        (a.out / f"{stem}.json").write_text(json.dumps({"photo": p.name, "warnings": res.warnings, "fruit": items}, indent=1))
        print(f"{p.name:22s} {len(items):2d} {a.kind}{'es' if a.kind == 'tomato' else 's'}  " +
              "  ".join(f"{r['length_mm']:.0f}" for r in items) + " mm" + (f"   ({'; '.join(res.warnings)})" if res.warnings else ""))
    if rows:
        with open(a.out / "fruit.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        summary_chart(a.out / "summary.png", rows, a.kind)
    if failed:
        print(f"not measured ({len(failed)}): {', '.join(failed)}")
    print(f"{len(rows)} fruit -> {a.out}/")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
