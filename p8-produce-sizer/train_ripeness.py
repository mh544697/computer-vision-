#!/usr/bin/env python3
"""Learn the colour of each ripeness stage from labelled photos.

  python train_ripeness.py data/tomato_train data/date_train -o models/ripeness.json

Each folder: photos/*.jpg + truth/*.json as tools/make_produce.py writes them (for your own
photos: the same truth format, with each fruit's outline and stage). Features are taken
after white-balancing each photo on its card, so photos under different light pool together.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from produce.ripeness import Ripeness, card_gains, colour_features


def samples_from(folder):
    out = []
    for tp in sorted((folder / "truth").glob("*.json")):
        img = cv2.imread(str(folder / "photos" / (tp.stem + ".jpg")))
        if img is None:
            continue
        tr = json.loads(tp.read_text())
        q = np.array(tr["card_corners_image"])
        if tr.get("reference") == "aruco":
            c = q.mean(0)
            gains = card_gains(img, c + (q - c) * 1.3, q)
        else:
            gains = card_gains(img, q)
        for it in tr["items"]:
            if it.get("cut_by_frame"):
                continue
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.int32(it["contour"])], 1)
            out.append((it["kind"], it["stage"], colour_features(img, m, gains)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("models/ripeness.json"))
    a = ap.parse_args(argv)
    S = [s for f in a.folders for s in samples_from(f)]
    if not S:
        raise SystemExit("no labelled fruit found")
    model = Ripeness.fit(S)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    correct = sum(model.predict(k, f)[0] == s for k, s, f in S)
    counts = {}
    for k, s, _ in S:
        counts.setdefault(k, {}).setdefault(s, 0)
        counts[k][s] += 1
    print(f"{len(S)} fruit: {counts}")
    print(f"training accuracy {correct / len(S):.1%} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
