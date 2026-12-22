#!/usr/bin/env python3
"""Figures for the README (needs the data/ folders from tools/make_carpark.py).

  python tools/figures.py --day data/day2 --lot out/lot.json --lot-nodist out/lot_nodist.json --out docs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking.lot import Lot  # noqa: E402
from parking.occupancy import Mog2Bays  # noqa: E402
from parking.pipeline import draw, frames, hhmm, load_models, FeatureExtractor, heights_from_names  # noqa: E402


def label(img, text, scale=0.6):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grab(day, idx):
    want, got = set(idx), {}
    for i, f in enumerate(frames(day / "day.mp4")):
        if i in want:
            got[i] = f
        if len(got) == len(want):
            break
    return [got[i] for i in idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=Path, required=True)
    ap.add_argument("--lot", type=Path, required=True)
    ap.add_argument("--lot-nodist", type=Path)
    ap.add_argument("--model", type=Path, default=Path("models/occupancy.json"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    lot = Lot.load(a.lot)
    truth = json.loads((a.day / "day.json").read_text())
    Y = np.array([[int(c) for c in r] for r in truth["occupied"]], bool)
    ids = [b.id for b in lot.bays]
    t0, dt = truth["start_hour"], truth["interval_s"] / 3600
    models, thr, _ = load_models(a.model)
    model = models["with_empty"]

    # 1. pipeline: frame with bays | ground + roof patches of a few bays | result
    i = int(np.argmin(np.abs(np.arange(len(Y)) * dt + t0 - 11.0)))
    f = grab(a.day, [i])[0]
    fx = FeatureExtractor(lot, lot.reference_image(), cv2.imread(str(a.day / "empty.jpg")),
                          judge=models["base"], heights=heights_from_names(model.features))
    X, sh, _ = fx(f)
    st = model.proba(X, fx.names) > 0.5
    over = f.copy()
    for b in lot.bays:
        cv2.polylines(over, [lot.outline(b).round().astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
    pick = [ids.index(k) for k in ("A3", "B5", "C3", "C7")]
    tiles = []
    for k in pick:
        g = lot.patches(f, sh, 0.0)[k]
        r = lot.patches(f, sh, 1.0)[k]
        t = np.hstack([cv2.resize(g, (64, 128), interpolation=cv2.INTER_NEAREST), np.full((128, 4, 3), 255, np.uint8),
                       cv2.resize(r, (64, 128), interpolation=cv2.INTER_NEAREST)])
        t = cv2.copyMakeBorder(t, 22, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"{ids[k]} {'car' if Y[i, k] else 'free'}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        tiles.append(t)
    strip = np.hstack(tiles)
    strip = cv2.copyMakeBorder(strip, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(strip, "canonical patches: ground (left) and roof height 1 m (right)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1, cv2.LINE_AA)
    left = label(cv2.resize(over, (640, 360), interpolation=cv2.INTER_AREA), f"1. calibrated bays ({hhmm(t0 + i * dt)})")
    right = label(cv2.resize(draw(f, lot, st, sh, hhmm(t0 + i * dt)), (640, 360), interpolation=cv2.INTER_AREA),
                  "3. result: free / occupied")
    mid = np.full((360, 640, 3), 255, np.uint8)
    s = min(620 / strip.shape[1], 300 / strip.shape[0])
    sm = cv2.resize(strip, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mid[40:40 + sm.shape[0], 10:10 + sm.shape[1]] = sm
    mid = label(mid, "2. every bay resampled the same way")
    cv2.imwrite(str(a.out / "pipeline.jpg"), np.hstack([left, mid, right]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 2. lens model: outlines with and without distortion, zoomed on a corner bay
    if a.lot_nodist:
        nd = Lot.load(a.lot_nodist)
        v = f.copy()
        for b, b2 in zip(lot.bays, nd.bays):
            cv2.polylines(v, [nd.outline(b2).round().astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.polylines(v, [lot.outline(b).round().astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        crops = []
        for k in ("A1", "C10"):
            c = lot.outline(lot.bays[ids.index(k)]).mean(0).astype(int)
            x0, y0 = max(0, c[0] - 110), max(0, c[1] - 70)
            crops.append(cv2.resize(v[y0:y0 + 140, x0:x0 + 220], (440, 280), interpolation=cv2.INTER_CUBIC))
        fig = np.hstack(crops)
        fig = cv2.copyMakeBorder(fig, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(fig, "green: bays with the calibrated lens model   red: same clicks, lens distortion ignored", (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.out / "lens_model.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 3. why MOG2 fails on a car park: parked cars melt into the background, light changes do not
    mog = Mog2Bays(lot)
    want = {int((h - t0) / dt) for h in (10.0, 14.0)}
    shots = {}
    for j, fr in enumerate(frames(a.day / "day.mp4")):
        small = cv2.resize(fr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        m = mog.sub.apply(small)
        if j in want:
            shots[j] = (fr, m)
        if j > max(want):
            break
    row = []
    for j in sorted(shots):
        fr, m = shots[j]
        mm = cv2.cvtColor(cv2.resize(((m == 255) * 255).astype(np.uint8), (fr.shape[1], fr.shape[0])), cv2.COLOR_GRAY2BGR)
        both = np.hstack([cv2.resize(fr, (480, 270)), cv2.resize(mm, (480, 270))])
        row.append(label(both, f"{hhmm(t0 + j * dt)}: frame | MOG2 foreground ({int(Y[j].sum())} bays really occupied)", 0.5))
    cv2.imwrite(str(a.out / "mog2.jpg"), np.vstack(row), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"figures -> {a.out}/")


if __name__ == "__main__":
    main()
