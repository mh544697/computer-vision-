#!/usr/bin/env python3
"""Screen chest X-rays with a trained model (coursework demo, NOT a diagnostic device).

  python predict.py xray1.jpeg folder_of_xrays/ --runs runs                 # best run by validation AUROC
  python predict.py xray.jpeg --checkpoint model.pt --operating-point youden
  python predict.py --runs runs --export best_model.pt

Prints P(pneumonia) and the decision at a threshold that was chosen on the validation set:
sens95 (default: keeps >= 95 % sensitivity, more false alarms), youden, or 0.5.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cxr.data import IMG_EXT, load_gray
from cxr.engine import predict
from cxr.models import Net


def best_checkpoint(runs):
    runs = Path(runs)
    best, bv = None, -1.0
    for line in (runs / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ck = runs / "checkpoints" / f"{r['run_id']}.pt"
        if r.get("kind") == "finetune" and ck.exists() and r.get("val_auroc", 0) > bv:
            best, bv = ck, r["val_auroc"]
    if best is None:
        raise SystemExit(f"no checkpoint in {runs}/checkpoints (run_experiments.py --save-checkpoints)")
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--operating-point", choices=["sens95", "youden", "0.5"], default="sens95")
    ap.add_argument("--export", type=Path)
    a = ap.parse_args(argv)
    path = a.checkpoint or best_checkpoint(a.runs)
    if a.export:
        a.export.write_bytes(Path(path).read_bytes())
        print(f"{path} -> {a.export}")
        return 0
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(ck["backbone"], 2, pretrained=False)
    net.load_state_dict(ck["state"])
    t = ck.get("thresholds", {}).get(f"at_{a.operating_point}", 0.5)
    files = []
    for p in a.inputs:
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    imgs, names = [], []
    for f in files:
        try:
            imgs.append(load_gray(f, 256))
            names.append(f.name)
        except Exception as e:
            print(f"{f}: unreadable ({e})")
    if not imgs:
        print("no images")
        return 1
    p = predict(net, np.stack(imgs), ck["input_size"])[:, 1]
    print(f"operating point {a.operating_point}: flag when P(pneumonia) >= {t:.3f}")
    for n, v in zip(names, p):
        print(f"  {n}: P(pneumonia) {v:.3f} -> {'FLAG for a radiologist' if v >= t else 'no flag'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
