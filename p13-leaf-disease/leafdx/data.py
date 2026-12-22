"""Datasets: find the images, put every source on one set of class names, split, cache.

Sources understood out of the box (any folder-per-class layout works):
  PlantVillage  .../Tomato___Bacterial_spot/*.JPG       (Kaggle copies, GitHub spMohanty/PlantVillage-Dataset)
                .../Tomato_Bacterial_spot/*.jpg          (the Kaggle "plantdisease" copy)
  PlantDoc      .../Tomato leaf bacterial spot/*.jpg     (field photos, GitHub pratikkayal/PlantDoc-Dataset)
  your own      .../bacterial_spot/*.jpg                 (any name containing the disease keywords)

The cache is a uint8 array (N, S, S, 3) in a .npy file opened memory-mapped, so 18 000
images at 256 px (3.5 GB) never have to fit in RAM and every epoch skips JPEG decoding.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# canonical class -> keyword patterns (lower case, on the folder name with "tomato" removed)
CLASSES = ["bacterial_spot", "early_blight", "late_blight", "leaf_mold", "septoria_leaf_spot", "spider_mites",
           "target_spot", "yellow_leaf_curl_virus", "mosaic_virus", "healthy"]
_PATTERNS = [("bacterial_spot", r"bacterial"), ("early_blight", r"early"), ("late_blight", r"late"),
             ("leaf_mold", r"mold|mould"), ("septoria_leaf_spot", r"septoria"), ("spider_mites", r"spider|mite"),
             ("target_spot", r"target"), ("yellow_leaf_curl_virus", r"yellow|curl"), ("mosaic_virus", r"mosaic"),
             ("healthy", r"healthy")]


def canonical(folder_name, crop="tomato"):
    """Folder name -> canonical class, or None. PlantDoc calls healthy tomato leaves just "Tomato leaf"."""
    n = folder_name.lower().replace("_", " ")
    if crop and crop not in n and not any(re.search(p, n) for _, p in _PATTERNS):
        return None
    rest = n.replace(crop, " ") if crop else n
    for cls, pat in _PATTERNS:
        if re.search(pat, rest):
            return cls
    if crop and re.fullmatch(r"\s*(leaf|leaves)?\s*", rest):
        return "healthy"
    return None


def scan(root, crop="tomato", require_crop=True):
    """[(path, class)] for every image in a folder whose name maps to a known class."""
    out = []
    for d in sorted(p for p in Path(root).rglob("*") if p.is_dir()):
        if require_crop and crop and crop not in d.name.lower():
            continue
        cls = canonical(d.name, crop)
        if cls is None:
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                out.append((f, cls))
    return out


def dedupe(items):
    """Drop byte-identical files (they would otherwise leak between train and test)."""
    seen, out, dup = set(), [], 0
    for p, c in items:
        h = hashlib.md5(Path(p).read_bytes()).hexdigest()
        if h in seen:
            dup += 1
            continue
        seen.add(h)
        out.append((p, c))
    return out, dup


def split(items, fractions=(0.7, 0.15, 0.15), seed=0, max_per_class=None):
    """Stratified split -> {"train": [...], "val": [...], "test": [...]}; optional cap per class (before splitting)."""
    rng = np.random.default_rng(seed)
    by = {}
    for p, c in items:
        by.setdefault(c, []).append((p, c))
    parts = {"train": [], "val": [], "test": []}
    for c in sorted(by):
        lst = by[c]
        idx = rng.permutation(len(lst))
        if max_per_class:
            idx = idx[:max_per_class]
        n = len(idx)
        n_tr, n_va = int(round(n * fractions[0])), int(round(n * fractions[1]))
        for name, sl in (("train", idx[:n_tr]), ("val", idx[n_tr:n_tr + n_va]), ("test", idx[n_tr + n_va:])):
            parts[name] += [lst[i] for i in sl]
    return parts


def load_square(path, size):
    """Shorter side to `size`, centre crop. EXIF rotation applied (phone photos)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def build_cache(items, out_dir, name, size=256, classes=CLASSES):
    """Write name_x.npy (N, size, size, 3) uint8, name_y.npy and name.json (paths, classes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(out_dir / f"{name}_x.npy", mode="w+", dtype=np.uint8, shape=(len(items), size, size, 3))
    y = np.zeros(len(items), np.int64)
    kept = []
    for i, (p, c) in enumerate(items):
        try:
            x[i] = load_square(p, size)
        except Exception as e:                      # a broken file must not kill a 20-minute job
            print(f"  skipped unreadable {p}: {e}")
            x[i] = 0
        y[i] = classes.index(c)
        kept.append(str(p))
    x.flush()
    np.save(out_dir / f"{name}_y.npy", y)
    (out_dir / f"{name}.json").write_text(json.dumps({"classes": classes, "paths": kept, "size": size}))
    return out_dir / f"{name}_x.npy"


def load_split(cache_dir, name, mmap=True):
    """(images uint8 (N,S,S,3), labels (N,), classes)"""
    cache_dir = Path(cache_dir)
    x = np.load(cache_dir / f"{name}_x.npy", mmap_mode="r" if mmap else None)
    y = np.load(cache_dir / f"{name}_y.npy")
    meta = json.loads((cache_dir / f"{name}.json").read_text())
    return x, y, meta["classes"]
