"""Per-bay occupancy: features, classifiers and temporal smoothing.

Three ways to call a bay occupied, from simplest to best (compared in evaluate.py):
  * edge density: a car has many edges, bare asphalt few          (the brief's option 2)
  * MOG2 foreground share inside the bay                           (the brief's option 1)
  * a logistic-regression classifier on a handful of lighting-normalised features
    (edges, gradients, texture, colour, dark/bright share, and - if an empty-lot photo is
    given - the change from that photo), trained on a labelled clip
followed by hysteresis smoothing over time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

BASE_FEATURES = ["edge_density", "grad_mean", "grad_std", "texture", "chroma", "chroma_p90", "dark_frac", "bright_frac"]
REF_FEATURES = ["ref_diff", "ref_struct"]


def lot_level(aisle_patches, bay_patches):
    """Typical asphalt brightness in this frame: the lighting reference for all features."""
    src = aisle_patches if aisle_patches else bay_patches
    vals = np.concatenate([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).ravel() for p in src])
    return float(np.median(vals)) + 1.0


def _grad(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def bay_features(patch, level, ref=None, ref_level=None):
    """Feature vector of one canonical bay patch (BGR uint8). `level` = lot_level of the frame."""
    g8 = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    g = g8.astype(np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    # Canny thresholds follow the lighting, so a dim evening frame is not "empty" by default
    lo = max(8.0, 0.35 * level)
    edges = cv2.Canny(g8, lo, 2.5 * lo)
    mag = _grad(g)
    f = [edges.mean() / 255.0, mag.mean() / level, mag.std() / level, g.std() / level,
         chroma.mean(), np.percentile(chroma, 90),
         float((g < 0.55 * level).mean()), float((g > 1.6 * level).mean())]
    if ref is not None:
        r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) * (level / ref_level)
        diff = float(np.mean(np.abs(g - r)) / level)
        a, b = mag.ravel() - mag.mean(), _grad(r).ravel()
        b = b - b.mean()
        ncc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
        f += [diff, 1.0 - ncc]
    return np.array(f, np.float32)


# ---- classifiers ----------------------------------------------------------------
@dataclass
class LinearModel:
    """Standardise -> logistic regression. Stored as plain JSON (no pickles)."""
    features: list
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    meta: dict = field(default_factory=dict)

    def proba(self, X, names=None):
        """X: (n, n_features) in this model's order, or any column order if `names` is given."""
        X = np.asarray(X, np.float64)
        if names is not None and list(names) != list(self.features):
            X = X[:, [list(names).index(n) for n in self.features]]
        z = ((X - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path):
        Path(path).write_text(json.dumps({"features": self.features, "mean": self.mean.tolist(),
                                          "scale": self.scale.tolist(), "coef": self.coef.tolist(),
                                          "intercept": float(self.intercept), "meta": self.meta}, indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return LinearModel(d["features"], np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]),
                           d["intercept"], d.get("meta", {}))

    @staticmethod
    def fit(X, y, names, C=1.0, meta=None):
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(X, np.float64)
        mean, scale = X.mean(0), X.std(0) + 1e-9
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit((X - mean) / scale, y)
        return LinearModel(list(names), mean, scale, clf.coef_[0], float(clf.intercept_[0]), meta or {})


def best_threshold(scores, y):
    """Threshold on a 1-D score that maximises balanced accuracy (for the baselines)."""
    s = np.asarray(scores)
    y = np.asarray(y).astype(bool)
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    best, bt = -1, cand[0]
    for t in cand:
        p = s > t
        ba = 0.5 * ((p & y).sum() / max(1, y.sum()) + (~p & ~y).sum() / max(1, (~y).sum()))
        if ba > best:
            best, bt = ba, t
    return float(bt)


class Mog2Bays:
    """MOG2 on a downscaled frame; score = share of foreground pixels inside each bay."""

    def __init__(self, lot, history=500, scale=0.5):
        self.lot, self.scale = lot, scale
        self.sub = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=16, detectShadows=True)

    def scores(self, frame, shift=(0.0, 0.0)):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        fg = self.sub.apply(small)
        fg = cv2.resize(((fg == 255) * 255).astype(np.uint8), (frame.shape[1], frame.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
        fg3 = cv2.merge([fg, fg, fg])
        return np.array([p[..., 0].mean() / 255.0 for p in self.lot.patches(fg3, shift)])


# ---- temporal smoothing ------------------------------------------------------------
class Hysteresis:
    """Per-bay smoothing: running average of the probability, two thresholds, minimum dwell.

    A bay turns occupied when the average stays above `on` for `dwell` frames and free when
    it stays below `off` for `dwell` frames, so one frame with a person walking through,
    a passing car or a shadow edge does not flip it."""

    def __init__(self, n, alpha=0.6, on=0.6, off=0.4, dwell=2, start=None):
        self.alpha, self.on, self.off, self.dwell = alpha, on, off, dwell
        self.avg = np.full(n, 0.5) if start is None else np.asarray(start, float)
        self.state = self.avg > 0.5
        self.count = np.zeros(n, int)

    def update(self, p):
        p = np.asarray(p, float)
        self.avg = self.alpha * p + (1 - self.alpha) * self.avg
        want = np.where(self.state, self.avg > self.off, self.avg > self.on)
        change = want != self.state
        self.count = np.where(change, self.count + 1, 0)
        flip = self.count >= self.dwell
        self.state = np.where(flip, want, self.state)
        self.count[flip] = 0
        return self.state.copy()
