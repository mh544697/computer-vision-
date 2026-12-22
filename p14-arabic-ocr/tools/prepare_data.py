#!/usr/bin/env python3
"""Load AHCD and Hijja, hold out validation sets, write the glyph cache (raw and normalised, 64 px).

  python tools/prepare_data.py --ahcd path/Arabic-Handwritten-Characters-Dataset --hijja path/Hijja2 --out data/cache
  python tools/prepare_data.py ... --ahcd-per-class 200 --hijja-per-class 200 --out data/cache_local   # the CPU runs

Writes, for D in {ahcd, hijja} and V in {raw, norm}:  D_V_{train,val,test}_{x,y}.npy
(validation = 10 % of each official training set, stratified; the official test sets untouched).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arocr.data import load_ahcd, load_hijja, normalise, per_class_subset, resize_raw, save_split, stratified_holdout  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ahcd", type=Path, required=True)
    ap.add_argument("--hijja", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--hijja-per-class", type=int, help="cap Hijja's training set per class (CPU runs)")
    ap.add_argument("--ahcd-per-class", type=int, help="cap AHCD's training set per class (CPU runs)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    sets = {"ahcd": load_ahcd(a.ahcd)}
    if a.hijja:
        sets["hijja"] = load_hijja(a.hijja)
    info = {}
    for name, d in sets.items():
        xtr, ytr = d["train"]
        cap = a.hijja_per_class if name == "hijja" else a.ahcd_per_class
        if cap:
            keep = per_class_subset(ytr, int(round(cap / 0.9)), a.seed)        # cap applies after the 10 % hold-out
            xtr, ytr = xtr[keep], ytr[keep]
        tr, va = stratified_holdout(ytr, 0.1, a.seed)
        parts = {"train": (xtr[tr], ytr[tr]), "val": (xtr[va], ytr[va]), "test": d["test"]}
        for split, (x, y) in parts.items():
            save_split(a.out, f"{name}_raw_{split}", np.stack([resize_raw(g, a.size) for g in x]), y)
            save_split(a.out, f"{name}_norm_{split}", np.stack([normalise(g, a.size) for g in x]), y)
            info[f"{name}_{split}"] = int(len(y))
        print(f"{name}: " + ", ".join(f"{s} {info[f'{name}_{s}']}" for s in ("train", "val", "test")))
    (a.out / "summary.json").write_text(json.dumps(info, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
