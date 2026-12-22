#!/usr/bin/env python3
"""Count Egyptian coins in overhead photos and add up their value.

Put the coins on a plain surface with an ID-1 sized card (any bank, national ID
or student card: 85.6 x 54 mm) somewhere in the frame, then:

  python count_coins.py photo.jpg                      # -> out/photo_coins.jpg + out/photo_coins.json
  python count_coins.py --folder photos/ --topdown     # batch, also save the rectified top-down view
  python count_coins.py photo.jpg --no-colour          # size only (ablation)
  python count_coins.py --calibrate calib.jpg --known 1egp   # one-off: photo of only 1-pound coins
  python count_coins.py photo.jpg --calib calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from coins.counter import Config, count_coins
from coins.denominations import load_spec

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOURS = {"25pt": (255, 255, 0), "50pt": (0, 165, 255), "1egp": (0, 230, 60), "50pt_old": (255, 80, 0)}


def annotate(img, res):
    out = img.copy()
    Hinv = np.linalg.inv(res.H)
    t = max(2, int(img.shape[1] / 600))
    for d in res.coins:
        c_top = cv2.perspectiveTransform(np.float64([[d.centre]]), res.H)[0, 0]
        r_top = d.diameter_mm * res.px_per_mm / 2
        ang = np.linspace(0, 2 * np.pi, 60)
        ring = c_top + r_top * np.c_[np.cos(ang), np.sin(ang)]
        ring = cv2.perspectiveTransform(ring[None], Hinv)[0].astype(np.int32)
        col = COLOURS.get(d.coin.key, (255, 0, 255)) if d.coin else (0, 0, 255)
        if d.flag:
            col = (0, 0, 255)
        cv2.polylines(out, [ring], True, col, t, cv2.LINE_AA)
        lab = (d.coin.label.split(" (")[0] if d.coin else "?") + ("!" if d.flag else "")
        org = (int(d.centre[0] - 6 * len(lab) * t / 2), int(ring[:, 1].min() - 4 * t))
        cv2.putText(out, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), 3 * t, cv2.LINE_AA)
        cv2.putText(out, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, col, t, cv2.LINE_AA)
        cv2.putText(out, f"{d.diameter_mm:.1f}mm", (int(d.centre[0] - 18 * t), int(d.centre[1] + 4 * t)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3 * t, (0, 0, 0), 2 * t, cv2.LINE_AA)
        cv2.putText(out, f"{d.diameter_mm:.1f}mm", (int(d.centre[0] - 18 * t), int(d.centre[1] + 4 * t)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3 * t, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    if res.card is not None:
        cv2.polylines(out, [res.card.astype(np.int32)], True, (255, 0, 255), t, cv2.LINE_AA)
        p = res.card.min(axis=0).astype(int)
        cv2.putText(out, "reference card", (p[0], max(20, p[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (255, 0, 255), t, cv2.LINE_AA)
    lines = [f"{k}: {v}" for k, v in sorted(res.counts.items())] + [f"TOTAL: {res.total_egp:.2f} EGP"]
    flagged = sum(1 for d in res.coins if d.flag)
    if flagged:
        lines.append(f"{flagged} coin(s) to check (red)")
    bw = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, t)[0][0] for s in lines) + 20
    cv2.rectangle(out, (10, 10), (10 + bw, 20 + 16 * t * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (20, 10 + 16 * t * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t,
                    (0, 255, 255) if s.startswith("TOTAL") else (255, 255, 255), t, cv2.LINE_AA)
    return out


def to_json(res, name):
    return {
        "image": name, "total_egp": float(res.total_egp), "counts": res.counts,
        "warning": res.debug.get("warning", ""),
        "px_per_mm": round(float(res.px_per_mm), 3),
        "card_corners": None if res.card is None else np.round(res.card, 1).tolist(),
        "coins": [{"denomination": d.coin.key if d.coin else None, "value_egp": d.coin.value_egp if d.coin else 0,
                   "diameter_mm": round(float(d.diameter_mm), 2), "colour": d.colour,
                   "b_centre": round(float(d.b_centre), 1), "b_ring": round(float(d.b_ring), 1),
                   "centre_px": np.round(d.centre, 1).tolist(), "flag": d.flag} for d in res.coins],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--no-colour", action="store_true", help="classify by size only")
    ap.add_argument("--no-rectify", action="store_true", help="use one px/mm scale, no perspective correction")
    ap.add_argument("--no-legacy", action="store_true", help="only current coins (no 2005 large 50 PT)")
    ap.add_argument("--spec", type=Path, help="JSON list of coins (key,label,value_egp,diameter_mm,colour)")
    ap.add_argument("--px-per-mm", type=float, help="known scale; skips the reference card")
    ap.add_argument("--calib", type=Path, help="calibration.json written by --calibrate")
    ap.add_argument("--calibrate", type=Path, help="photo containing only coins of the --known denomination")
    ap.add_argument("--known", help="denomination key in the calibration photo (25pt, 50pt, 1egp)")
    ap.add_argument("--topdown", action="store_true", help="also save the rectified top-down view")
    a = ap.parse_args(argv)

    spec = load_spec(a.spec, legacy=not a.no_legacy)
    cfg = Config(rectify=not a.no_rectify, use_colour=not a.no_colour, px_per_mm=a.px_per_mm)
    if a.calib:
        for k, v in json.loads(a.calib.read_text()).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.calibrate:
        if not a.known:
            ap.error("--calibrate needs --known <denomination key>")
        coin = next((c for c in spec if c.key == a.known), None)
        if coin is None:
            ap.error(f"--known must be one of: {', '.join(c.key for c in spec)}")
        img = cv2.imread(str(a.calibrate))
        if img is None:
            ap.error(f"cannot read {a.calibrate}")
        cfg.use_colour = False
        try:
            res = count_coins(img, [coin], cfg)
        except RuntimeError as e:
            print(f"{a.calibrate.name}: {e}")
            return 1
        meas = np.array([d.diameter_mm + cfg.diameter_offset_mm for d in res.coins])
        if len(meas) < 3:
            print("need at least 3 coins in the calibration photo")
            return 1
        b_obs = np.array([[d.b_centre, d.b_ring] for d in res.coins])
        calib = {"diameter_offset_mm": round(float(np.median(meas) - coin.diameter_mm), 3)}
        out = a.out / "calibration.json"
        out.write_text(json.dumps(calib, indent=2))
        print(f"{len(meas)} x {coin.label}: measured {np.median(meas):.2f} mm (spread {meas.std():.2f}) "
              f"vs true {coin.diameter_mm} mm -> offset {calib['diameter_offset_mm']:+.3f} mm\n"
              f"colour b* centre/ring median: {np.median(b_obs, axis=0).round(1).tolist()}\n-> {out}")
        return 0

    paths = list(a.images)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        ap.error("give photos or --folder")
    grand, skipped, used = 0.0, [], set()
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: cannot read this file as an image, skipped")
            skipped.append(p.name)
            continue
        try:
            res = count_coins(img, spec, cfg)
        except RuntimeError as e:
            print(f"{p.name}: {e}")
            skipped.append(p.name)
            continue
        stem = p.stem
        while stem in used:            # same name in two folders: don't overwrite
            stem += "_"
        used.add(stem)
        cv2.imwrite(str(a.out / f"{stem}_coins.jpg"), annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 90])
        (a.out / f"{stem}_coins.json").write_text(json.dumps(to_json(res, p.name), indent=2))
        if a.topdown:
            cv2.imwrite(str(a.out / f"{stem}_topdown.jpg"), res.topdown, [cv2.IMWRITE_JPEG_QUALITY, 90])
        summary = ", ".join(f"{v} x {k}" for k, v in sorted(res.counts.items()))
        flags = [d.flag for d in res.coins if d.flag]
        print(f"{p.name:24s} {len(res.coins):3d} coins  {res.total_egp:7.2f} EGP   ({summary})"
              + (f"  [check: {'; '.join(flags)}]" if flags else ""))
        if res.debug.get("warning"):
            print(f"   WARNING: {res.debug['warning']}")
        elif not res.coins:
            print("   WARNING: a card was found but no coins. If there are coins in the photo, the magenta "
                  "outline in the annotated image is probably not the card.")
        grand += res.total_egp
    if len(paths) > 1:
        print(f"{'ALL':24s}           {grand:7.2f} EGP")
    if skipped:
        print(f"not counted ({len(skipped)}): {', '.join(skipped)}")
    print(f"annotated images + JSON -> {a.out}/")
    return 0 if len(skipped) < len(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
