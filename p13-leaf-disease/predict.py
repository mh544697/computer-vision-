#!/usr/bin/env python3
"""Diagnose leaf photos with a trained model.

  python predict.py leaf.jpg more_leaves/ --runs runs            # the best fine-tuned run (by validation)
  python predict.py leaf.jpg --checkpoint runs/checkpoints/<id>.pt
  python predict.py --runs runs --export best_model.pt           # one file for app.py / Hugging Face Spaces

Prints the top-3 classes with probabilities. Remember the field results in the README: a model
trained on PlantVillage lab photos is much less reliable on photos taken in a field.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from leafdx.data import IMG_EXT, load_square
from leafdx.engine import predict
from leafdx.models import Net


def best_checkpoint(runs):
    runs = Path(runs)
    best, best_val = None, -1.0
    for line in (runs / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ck = runs / "checkpoints" / f"{r['run_id']}.pt"
        if r.get("kind") == "finetune" and ck.exists() and r["val_acc"] > best_val:
            best, best_val = ck, r["val_acc"]
    if best is None:
        raise SystemExit(f"no fine-tuned checkpoint in {runs}/checkpoints (run with --save-checkpoints)")
    return best


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(ck["backbone"], len(ck["classes"]), pretrained=False)
    net.load_state_dict(ck["state"])
    return net.eval(), ck["classes"], ck["input_size"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--export", type=Path, help="copy the chosen checkpoint here and stop")
    a = ap.parse_args(argv)
    ck = a.checkpoint or best_checkpoint(a.runs)
    if a.export:
        a.export.write_bytes(Path(ck).read_bytes())
        print(f"{ck} -> {a.export}")
        return 0
    net, classes, size = load_model(ck)
    paths = []
    for p in a.inputs:
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    if not paths:
        print("no images given")
        return 1
    imgs, ok = [], []
    for p in paths:
        try:
            imgs.append(load_square(p, 256))
            ok.append(p)
        except Exception as e:
            print(f"{p}: unreadable ({e})")
    if not imgs:
        return 1
    prob = predict(net, np.stack(imgs), size, tta=True)
    for p, pr in zip(ok, prob):
        top = np.argsort(-pr)[:3]
        print(f"{p.name}: " + ", ".join(f"{classes[i].replace('_', ' ')} {100 * pr[i]:.0f}%" for i in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
