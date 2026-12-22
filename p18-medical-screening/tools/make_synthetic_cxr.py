#!/usr/bin/env python3
"""A SYNTHETIC stand-in for the chest X-ray dataset, to test the code without the real data.

  python tools/make_synthetic_cxr.py --out data/synthetic_cxr --patients 120

Writes chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/ with Kermany-style file names
(IM-0001-0001.jpeg, person12_bacteria_3.jpeg, ...), 1-3 images per patient, ~1:3 normal:pneumonia.
Drawn anatomy (torso, lung fields, ribs, spine, heart, a side marker); "bacterial" pneumonia is a
dense lobar opacity, "viral" a diffuse bilateral haze. Nothing here is medical data: numbers
measured on it only show that the pipeline runs end to end.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

S = 256


def patient_params(rng):
    return {"cx": S / 2 + rng.normal(0, 6), "lung_w": rng.uniform(40, 52), "lung_h": rng.uniform(70, 88),
            "gap": rng.uniform(16, 24), "heart": rng.uniform(26, 36), "tissue": rng.uniform(150, 190)}


def draw(rng, P, kind):
    img = np.full((S, S), 20.0)
    cv2.ellipse(img, (int(P["cx"]), int(S * 0.58)), (int(S * 0.43), int(S * 0.52)), 0, 0, 360, P["tissue"], -1)
    lungs = np.zeros((S, S), np.float32)
    for side in (-1, 1):
        cv2.ellipse(lungs, (int(P["cx"] + side * (P["gap"] + P["lung_w"] / 2)), int(S * 0.5)),
                    (int(P["lung_w"] / 2 + 6), int(P["lung_h"])), side * 6, 0, 360, 1.0, -1)
    lungs = cv2.GaussianBlur(lungs, (0, 0), 5)
    img = img * (1 - 0.62 * lungs)
    for k in range(8):                                    # ribs
        y = int(S * 0.28 + k * 17)
        for side in (-1, 1):
            cv2.ellipse(img, (int(P["cx"] + side * 14), y), (int(P["lung_w"] + 30), 18), 0, 200 if side < 0 else -20,
                        340 if side < 0 else 160, P["tissue"] * 0.75, 3, cv2.LINE_AA)
    cv2.rectangle(img, (int(P["cx"] - 9), 30), (int(P["cx"] + 9), S - 10), P["tissue"] * 1.05, -1)       # spine
    cv2.ellipse(img, (int(P["cx"] + 20), int(S * 0.64)), (int(P["heart"]), int(P["heart"] * 0.8)), 20, 0, 360,
                P["tissue"] * 0.95, -1)
    if kind == "bacteria":                                # lobar consolidation, one lung
        side = rng.choice([-1, 1])
        c = (int(P["cx"] + side * (P["gap"] + P["lung_w"] / 2 + rng.normal(0, 6))), int(S * rng.uniform(0.45, 0.65)))
        op = np.zeros((S, S), np.float32)
        cv2.ellipse(op, c, (int(rng.uniform(14, 24)), int(rng.uniform(18, 30))), rng.uniform(0, 180), 0, 360, 1.0, -1)
        img += 95 * cv2.GaussianBlur(op, (0, 0), 6) * lungs
    elif kind == "virus":                                 # diffuse interstitial haze, both lungs
        tex = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 2.5)
        img += (32 + 22 * np.clip(tex, -1, 2)) * lungs
    mark = np.zeros((S, S), np.uint8)                     # putText draws on uint8 only
    cv2.putText(mark, "R", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2, cv2.LINE_AA)
    img = np.maximum(img, mark.astype(np.float32) * (235 / 255))
    M = cv2.getRotationMatrix2D((S / 2, S / 2), rng.normal(0, 3), rng.uniform(0.93, 1.05))
    M[:, 2] += rng.normal(0, 5, 2)
    img = cv2.warpAffine(img.astype(np.float32), M, (S, S), borderValue=20)
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4)) + rng.normal(0, 6, (S, S))
    return np.clip(img, 0, 255).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic_cxr"))
    ap.add_argument("--patients", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    root = a.out / "chest_xray"
    n = {"train": 0, "val": 0, "test": 0}
    for pid in range(1, a.patients + 1):
        split = "test" if pid % 6 == 0 else "val" if pid % 25 == 0 else "train"
        P = patient_params(rng)
        kind = rng.choice(["none", "bacteria", "virus"], p=[0.27, 0.48, 0.25])
        for k in range(int(rng.integers(1, 4))):
            if kind == "none":
                d, name = "NORMAL", f"IM-{pid:04d}-{k + 1:04d}.jpeg"
            else:
                d, name = "PNEUMONIA", f"person{pid}_{kind}_{k + 1}.jpeg"
            (root / split / d).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / split / d / name), draw(rng, P, kind), [cv2.IMWRITE_JPEG_QUALITY, 90])
            n[split] += 1
    print(f"synthetic chest X-rays -> {root} ({n})")


if __name__ == "__main__":
    main()
