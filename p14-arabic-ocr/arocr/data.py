"""Arabic handwritten letters: AHCD (adults) and Hijja (children), one label set, one glyph format.

  AHCD   16 800 letters by 60 adult writers, 32 x 32, train/test writers disjoint (13 440 / 3 360).
         github.com/mloey/Arabic-Handwritten-Characters-Dataset  (the CSV images are stored transposed)
  Hijja  47 434 letters by 591 children aged 7-12, 32 x 32, all positional forms, official split
         37 933 / 9 501. github.com/israksu/Hijja2  (class 29, hamza, is not in AHCD: dropped)

Every glyph is stored as white ink on black, uint8. "normalised" glyphs are cropped to the
bounding box of all their ink (dots included), centred on a square with a margin and resized:
the classical preprocessing step of the pipeline, the same one the word reader applies to
each segmented letter.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np

LETTERS = [("alef", "ا"), ("beh", "ب"), ("teh", "ت"), ("theh", "ث"), ("jeem", "ج"), ("hah", "ح"), ("khah", "خ"),
           ("dal", "د"), ("thal", "ذ"), ("reh", "ر"), ("zain", "ز"), ("seen", "س"), ("sheen", "ش"), ("sad", "ص"),
           ("dad", "ض"), ("tah", "ط"), ("zah", "ظ"), ("ain", "ع"), ("ghain", "غ"), ("feh", "ف"), ("qaf", "ق"),
           ("kaf", "ك"), ("lam", "ل"), ("meem", "م"), ("noon", "ن"), ("heh", "ه"), ("waw", "و"), ("yeh", "ي")]
CLASSES = [n for n, _ in LETTERS]
GLYPH = {n: g for n, g in LETTERS}
INDEX_OF_GLYPH = {g: i for i, (_, g) in enumerate(LETTERS)}


def load_ahcd(root):
    """{'train': (x, y), 'test': (x, y)}; x uint8 (N, 32, 32) white on black, y in 0..27."""
    root = Path(root)
    z = zipfile.ZipFile(next(root.glob("*CSV*.zip")))
    names = z.namelist()

    def read(part, kind):
        n = next(x for x in names if part in x and kind in x)
        return np.loadtxt(io.TextIOWrapper(z.open(n)), delimiter=",")
    out = {}
    for part, key in (("Train", "train"), ("Test", "test")):
        x = read(part, "Images").reshape(-1, 32, 32).transpose(0, 2, 1)       # stored transposed
        y = read(part, "Label").astype(np.int64).ravel() - 1
        out[key] = (np.clip(x, 0, 255).astype(np.uint8), y)
    return out


def load_hijja(root, drop_hamza=True):
    """{'train': (x, y), 'test': (x, y)} from Hijja2's CSV.zip; same format as load_ahcd."""
    root = Path(root)
    zp = root / "CSV.zip" if (root / "CSV.zip").exists() else next(root.rglob("CSV.zip"))
    z = zipfile.ZipFile(zp)

    def read(name):
        n = next(x for x in z.namelist() if x.endswith(name) and "__MACOSX" not in x)
        return np.loadtxt(io.TextIOWrapper(z.open(n)), delimiter=",", skiprows=1)
    out = {}
    for key in ("train", "test"):
        x = read(f"X_{key}.csv").reshape(-1, 32, 32)
        y = read(f"y_{key}.csv").astype(np.int64).ravel() - 1
        if drop_hamza:
            keep = y < 28
            x, y = x[keep], y[keep]
        out[key] = (np.clip(x, 0, 255).astype(np.uint8), y)
    return out


def normalise(img, size=64, margin=0.12, min_ink=3):
    """Crop to all the ink (dots too), centre on a square with a margin, resize. White ink on black in and out."""
    img = np.asarray(img, np.uint8)
    t, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 20:                                   # a nearly empty image: Otsu would split the noise
        bw = (img > 64).astype(np.uint8) * 255
    ys, xs = np.nonzero(bw)
    if len(xs) < min_ink:
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = int(round(max(h, w) * (1 + 2 * margin)))
    canvas = np.zeros((side, side), np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=interp)


def resize_raw(img, size=64):
    return cv2.resize(np.asarray(img, np.uint8), (size, size), interpolation=cv2.INTER_LINEAR)


def stratified_holdout(y, frac=0.1, seed=0):
    """(train_idx, val_idx) holding out `frac` of each class."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = max(1, int(round(frac * len(idx))))
        va += list(idx[:k])
        tr += list(idx[k:])
    return np.array(sorted(tr)), np.array(sorted(va))


def per_class_subset(y, n, seed=0):
    rng = np.random.default_rng(seed)
    return np.array(sorted(i for c in np.unique(y) for i in rng.permutation(np.where(y == c)[0])[:n]))


def save_split(cache, name, x, y):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"{name}_x.npy", np.ascontiguousarray(x))
    np.save(cache / f"{name}_y.npy", np.asarray(y, np.int64))


def load_split(cache, name, mmap=True):
    cache = Path(cache)
    return (np.load(cache / f"{name}_x.npy", mmap_mode="r" if mmap else None), np.load(cache / f"{name}_y.npy"),
            CLASSES)
