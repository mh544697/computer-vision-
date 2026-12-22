"""Classical baseline (Week 11): hand-made colour and texture features of the leaf, then kNN.

1. Leaf mask: the leaf is saturated, the PlantVillage background is grey -> Otsu on HSV
   saturation (+ dark-pixel guard), morphological clean-up, largest component, holes filled
   (lesions are dark and greyish, so they would otherwise be cut out of the leaf).
2. Features of the masked leaf:
   colour  - HSV histograms (hue 24, saturation 8, value 8 bins) and Lab colour moments
             (mean, std, skew): disease = yellowing, browning, dark lesions;
   texture - uniform LBP histograms at radius 1 and 3 (spots, mosaic, mould) and GLCM
             statistics (contrast, homogeneity, energy, correlation) over 4 angles.
3. kNN on standardised features; k and the distance chosen on the validation split.

The same features computed on the *background* only (leaf masked out), or on the four image
corners alone, measure how much a classifier can learn from the photo set-up instead of the
disease: the "shortcut" test.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {"colour": ("hsv", "lab"), "texture": ("lbp", "glcm"), "colour+texture": ("hsv", "lab", "lbp", "glcm")}


def leaf_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    t, _ = cv2.threshold(cv2.GaussianBlur(s, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((s > max(0.8 * t, 35)) & (v > 25)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    # lesions are dark and grey, i.e. "background-like": fill every hole not connected to the border
    h, w = m.shape
    ff = np.pad(m, 1).copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    m = (ff[1:-1, 1:-1] != 2).astype(np.uint8)
    if m.sum() < 0.03 * m.size:                       # nothing found: use the whole picture
        m[:] = 1
    return m.astype(bool)


def _hist(x, bins, rng):
    h = np.histogram(x, bins=bins, range=rng)[0].astype(np.float32)
    return h / max(h.sum(), 1)


def features(rgb, region="leaf", parts=("hsv", "lab", "lbp", "glcm")):
    """1-D feature vector of one image (uint8 RGB). region: 'leaf', 'background', 'corners' or 'all'."""
    m = leaf_mask(rgb)
    if region == "corners":                          # four corner squares only (12 % of the side each)
        c = max(4, int(0.12 * m.shape[0]))
        m = np.zeros_like(m)
        m[:c, :c] = m[:c, -c:] = m[-c:, :c] = m[-c:, -c:] = True
    elif region == "background":
        m = ~m
        if m.sum() < 50:
            m[:] = True
    elif region == "all":
        m = np.ones_like(m)
    out = []
    if "hsv" in parts:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[m]
        out += [_hist(hsv[:, 0], 24, (0, 180)), _hist(hsv[:, 1], 8, (0, 256)), _hist(hsv[:, 2], 8, (0, 256))]
    if "lab" in parts:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[m].astype(np.float32)
        mu, sd = lab.mean(0), lab.std(0) + 1e-6
        out.append(np.concatenate([mu, sd, (((lab - mu) / sd) ** 3).mean(0)]))
    if "lbp" in parts or "glcm" in parts:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if "lbp" in parts:
        for r in (1, 3):
            lbp = local_binary_pattern(g, 8, r, method="uniform")
            out.append(_hist(lbp[m], 10, (0, 10)))
    if "glcm" in parts:
        ys, xs = np.where(m)
        crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1] // 8          # 32 grey levels
        cm = graycomatrix(crop, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
        out.append(np.array([graycoprops(cm, p).mean(axis=1) for p in ("contrast", "homogeneity", "energy",
                                                                       "correlation")]).ravel())
    return np.concatenate(out).astype(np.float32)


def feature_matrix(images, size=128, region="leaf", parts=("hsv", "lab", "lbp", "glcm")):
    """Features for a stack of uint8 images (resized to `size` first: texture at one scale)."""
    rows = []
    for im in images:
        im = np.asarray(im)
        if im.shape[0] != size:
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        rows.append(features(im, region, parts))
    return np.stack(rows)


def part_columns(parts_all=("hsv", "lab", "lbp", "glcm")):
    """Column ranges of each feature family in features(parts=parts_all)."""
    sizes = {"hsv": 40, "lab": 9, "lbp": 20, "glcm": 8}
    cols, i = {}, 0
    for p in parts_all:
        cols[p] = (i, i + sizes[p])
        i += sizes[p]
    return cols


def select(F, parts, parts_all=("hsv", "lab", "lbp", "glcm")):
    cols = part_columns(parts_all)
    return np.concatenate([F[:, slice(*cols[p])] for p in parts], axis=1)


class KNN:
    """Standardise, then kNN (distance-weighted votes)."""

    def __init__(self, k=5, metric="euclidean"):
        self.k, self.metric = k, metric
        self.scaler = StandardScaler()
        self.clf = KNeighborsClassifier(n_neighbors=k, metric=metric, weights="distance")

    def fit(self, X, y):
        self.clf.fit(self.scaler.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.clf.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self.scaler.transform(X))
