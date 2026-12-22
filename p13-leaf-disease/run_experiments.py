#!/usr/bin/env python3
"""Run the experiment groups (see leafdx/experiments.py); finished runs are skipped.

  python run_experiments.py --cache data/cache --scale full --out runs                 # everything, GPU
  python run_experiments.py --cache data/cache300 --scale local --out runs --groups lr_sweep backbones
  python run_experiments.py ... --list                                                 # what is done

Then: python report.py --runs runs --out docs
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from leafdx.experiments import GROUPS, Runner


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--scale", choices=["local", "full", "tiny"], default="full")
    ap.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: 2 on GPU, 0 on CPU)")
    ap.add_argument("--weights-dir", type=Path, help="offline weights: <backbone>.safetensors")
    ap.add_argument("--save-checkpoints", action="store_true")
    ap.add_argument("--threads", type=int, help="CPU threads for torch")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    workers = a.workers if a.workers is not None else (2 if device == "cuda" else 0)
    r = Runner(a.cache, a.out, a.scale, device, workers, a.weights_dir, a.save_checkpoints)
    if a.list:
        from collections import Counter
        c = Counter(g for x in r.done.values() for g in x.get("groups", [x["group"]]))
        for g in GROUPS:
            print(f"  {g:16s} {c.get(g, 0)} runs done")
        return 0
    print(f"device {device}, scale {a.scale}, {len(r.done)} runs already done")
    for g in a.groups:
        t0 = time.perf_counter()
        n0 = len(r.done)
        r.run(g)
        print(f"== {g}: {len(r.done) - n0} new runs, {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
