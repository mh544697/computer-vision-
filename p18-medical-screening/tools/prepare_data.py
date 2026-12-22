#!/usr/bin/env python3
"""Scan the chest X-ray folders, split train/val by patient, cache 256 px grayscale arrays.

  python tools/prepare_data.py --root /path/chest_xray --out data/cache
  python tools/prepare_data.py --medmnist pneumoniamnist_224.npz --out data/cache_mm     # MedMNIST instead

Prints the class balance and checks that no patient is in both train and validation.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import build_cache, cache_medmnist, patient_split, scan  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--medmnist", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.medmnist:
        cache_medmnist(a.medmnist, a.out)
        print(f"MedMNIST -> {a.out}")
        return
    if not a.root:
        ap.error("give --root (the chest_xray folder) or --medmnist")
    s = scan(a.root)
    tr, va = patient_split(s["train"] + s["val"], a.val_frac, a.seed)
    parts = {"train": tr, "val": va, "test": s["test"]}
    assert not ({p for _, _, p, _ in tr} & {p for _, _, p, _ in va}), "patient leak between train and val"
    summary = {}
    for name, items in parts.items():
        build_cache(items, a.out, name, a.size)
        c = Counter(lab for _, lab, _, _ in items)
        st = Counter(sub for _, lab, _, sub in items if lab == 1)
        summary[name] = {"normal": c[0], "pneumonia": c[1], "bacteria": st["bacteria"], "virus": st["virus"],
                         "patients": len({p for _, _, p, _ in items})}
        print(f"  {name}: {len(items)} images ({c[0]} normal, {c[1]} pneumonia: {st['bacteria']} bacterial, "
              f"{st['virus']} viral), {summary[name]['patients']} patients")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
