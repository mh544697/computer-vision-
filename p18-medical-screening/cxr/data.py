"""Pediatric chest X-rays (Kermany et al. 2018): NORMAL vs PNEUMONIA, with patient-level splits.

Layout (Kaggle "paultimothymooney/chest-xray-pneumonia", or Mendeley 10.17632/rscbjbr9sj):
  chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
  NORMAL:     IM-0115-0001.jpeg, NORMAL2-IM-1427-0001.jpeg        patient = the IM number
  PNEUMONIA:  person1_bacteria_1.jpeg, person1_virus_6.jpeg      patient = person<N>; subtype = bacteria/virus

Why patient-level splits: many patients have several X-rays. A random image-level split puts
the same child in training and validation, and validation accuracy then measures recognising
the child, not the disease. The official validation folder has only 16 images, so train + val
are re-split by patient (85/15, stratified by class); the official test set is kept as is.

Also reads MedMNIST's pneumoniamnist(_224).npz (same source images, pre-split) with --medmnist.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["normal", "pneumonia"]
IMG_EXT = {".jpeg", ".jpg", ".png"}


def parse_name(path):
    """-> (label 0/1, patient id, subtype 'none'|'bacteria'|'virus')."""
    p = Path(path)
    name = p.name.lower()
    cls = 1 if "pneumonia" in p.parent.name.lower() else 0
    m = re.match(r"(person\d+)_(bacteria|virus)", name)
    if m:
        return cls, m.group(1), m.group(2)
    m = re.search(r"im-(\d+)", name)
    pid = f"im{m.group(1)}" if m else p.stem
    return cls, pid, ("bacteria" if "bacteria" in name else "virus" if "virus" in name else "none")


def scan(root):
    """{'train': [...], 'val': [...], 'test': [...]} of (path, label, patient, subtype)."""
    root = Path(root)
    base = next((d for d in [root, root / "chest_xray", root / "chest_xray" / "chest_xray"] if (d / "test").exists()), None)
    if base is None:
        raise FileNotFoundError(f"no chest_xray/{{train,val,test}} under {root}")
    out = {}
    for split in ("train", "val", "test"):
        items = []
        for cls_dir in sorted((base / split).glob("*")):
            if not cls_dir.is_dir() or cls_dir.name.upper() not in ("NORMAL", "PNEUMONIA"):
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    items.append((f, *parse_name(f)))
        out[split] = items
    return out


def patient_split(items, val_frac=0.15, seed=0):
    """Split by patient, per class, so no child is in both parts."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for cls in (0, 1):
        pats = sorted({it[2] for it in items if it[1] == cls})
        pats = list(rng.permutation(pats))
        n_val = max(1, int(round(val_frac * len(pats))))
        val_p = set(pats[:n_val])
        for it in items:
            if it[1] == cls:
                (va if it[2] in val_p else tr).append(it)
    return tr, va


def load_gray(path, size):
    """Shorter side to `size`, centre crop, grayscale uint8."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def build_cache(items, out_dir, name, size=256):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(out_dir / f"{name}_x.npy", mode="w+", dtype=np.uint8, shape=(len(items), size, size))
    for i, it in enumerate(items):
        try:
            x[i] = load_gray(it[0], size)
        except Exception as e:
            print(f"  skipped unreadable {it[0]}: {e}")
            x[i] = 0
    x.flush()
    np.save(out_dir / f"{name}_y.npy", np.array([it[1] for it in items], np.int64))
    (out_dir / f"{name}.json").write_text(json.dumps({"classes": CLASSES, "size": size,
                                                      "paths": [str(it[0]) for it in items],
                                                      "patients": [it[2] for it in items],
                                                      "subtypes": [it[3] for it in items]}))


def cache_medmnist(npz, out_dir):
    """MedMNIST pneumoniamnist*.npz -> the same cache format (no patient ids or subtypes in it)."""
    d = np.load(npz)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        x = d[f"{split}_images"]
        y = d[f"{split}_labels"].ravel().astype(np.int64)
        np.save(out_dir / f"{split}_x.npy", x.astype(np.uint8))
        np.save(out_dir / f"{split}_y.npy", y)
        (out_dir / f"{split}.json").write_text(json.dumps({"classes": CLASSES, "size": int(x.shape[1]),
                                                           "patients": [f"img{i}" for i in range(len(y))],
                                                           "subtypes": ["unknown"] * len(y)}))


def load_split(cache, name, mmap=True):
    cache = Path(cache)
    x = np.load(cache / f"{name}_x.npy", mmap_mode="r" if mmap else None)
    y = np.load(cache / f"{name}_y.npy")
    meta = json.loads((cache / f"{name}.json").read_text())
    return x, y, meta
