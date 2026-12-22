"""Ripeness from colour, after white-balancing on the reference card.

The card is white, so whatever colour it has in the photo is the colour of the light.
Scaling the channels so the card comes out neutral removes warm/cool/fluorescent casts,
which otherwise move a "turning" tomato into "light red" or a "khalal" date into "rutab".

Features per fruit: median Lab L*, a*, b* and hue angle of its pixels (mask eroded, specular
highlights and the darkest shadow pixels dropped). Classifier: nearest centroid with a
per-feature scale, learned from labelled photos (train_ripeness.py), stored as JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

FEATURES = ["L", "a", "b", "hue_cos", "hue_sin", "chroma"]


def card_gains(img, white_quad, hole=None):
    """Per-channel gains that make the white reference neutral (or ones if none). `hole`:
    a polygon inside it to leave out (the printed ArUco pattern)."""
    if white_quad is None:
        return np.ones(3)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(white_quad).astype(np.int32), 255)
    m = cv2.erode(m, np.ones((15, 15), np.uint8))
    if hole is not None:
        cv2.fillConvexPoly(m, np.round(hole).astype(np.int32), 0)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
    px = img[m > 0].reshape(-1, 3).astype(np.float64)
    if len(px) < 50:
        return np.ones(3)
    lum = px.mean(1)
    white = px[lum >= np.percentile(lum, 55)]             # the printing is darker: ignore it
    mean = white.mean(0)
    return mean.mean() / np.maximum(mean, 1.0)


def colour_features(img, mask, gains):
    """Feature vector of one fruit (mask uint8/bool)."""
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    if m.sum() < 30:
        m = mask.astype(np.uint8)
    px = img[m > 0].reshape(-1, 3).astype(np.float32) * gains.astype(np.float32)
    px = np.clip(px, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    L = lab[:, 0]
    keep = (L < np.percentile(L, 92)) & (L > np.percentile(L, 8))   # drop highlights and deep shadow
    lab = lab[keep] if keep.sum() > 20 else lab
    a, b = lab[:, 1] - 128, lab[:, 2] - 128
    L, a, b = float(np.median(lab[:, 0])), float(np.median(a)), float(np.median(b))
    h = np.arctan2(b, a)
    return np.array([L, a, b, np.cos(h), np.sin(h), float(np.hypot(a, b))])


class Ripeness:
    def __init__(self, centroids: dict, scale):
        self.centroids = {k: {s: np.asarray(v, float) for s, v in d.items()} for k, d in centroids.items()}
        self.scale = np.asarray(scale, float)

    def predict(self, kind, f):
        cs = self.centroids.get(kind)
        if not cs:
            return None, None
        d = {s: float(np.linalg.norm((f - c) / self.scale)) for s, c in cs.items()}
        best = min(d, key=d.get)
        others = sorted(d.values())
        margin = (others[1] - others[0]) if len(others) > 1 else 0.0
        return best, margin

    @staticmethod
    def fit(samples):
        """samples: list of (kind, stage, feature vector)."""
        X = np.array([f for _, _, f in samples])
        scale = X.std(0) + 1e-6
        cents = {}
        for kind, stage, f in samples:
            cents.setdefault(kind, {}).setdefault(stage, []).append(f)
        cents = {k: {s: np.mean(v, axis=0).tolist() for s, v in d.items()} for k, d in cents.items()}
        return Ripeness(cents, scale)

    def save(self, path):
        Path(path).write_text(json.dumps({"features": FEATURES, "scale": self.scale.tolist(),
                                          "centroids": {k: {s: np.round(v, 3).tolist() for s, v in d.items()}
                                                        for k, d in self.centroids.items()}}, indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return Ripeness(d["centroids"], d["scale"])
