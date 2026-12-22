"""The experiment plan for the letter classifier. One row per run in RUNS/results.jsonl; resumable.

  lr_sweep        pretrained MobileNetV3 (full fine-tune): 5 learning rates; the from-scratch CNN: 4
  models          from-scratch CNN | same MobileNetV3 with random weights | pretrained: MobileNetV3,
                  ResNet18-D, EfficientNet-B0 | MobileNetV3 frozen (only the new head learns)
  input_size      32 / 64 / 96 px
  augmentation    none / affine / strong (affine + elastic + stroke thickness + erasing)
  preprocessing   raw 32 px glyphs vs normalised (cropped to the ink, centred)
  cross_dataset   train on AHCD (adults) / Hijja (children) / both -> test on each
  optimizers      SGD / Adam / AdamW;  schedulers: constant / cosine / one-cycle
  backbone_lr     the pretrained layers' LR as a share of the head's: 0.1 / 0.3 / 1.0

Every run is scored on the AHCD test set and the Hijja test set (accuracy, macro-F1, per-letter recall).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import CLASSES, load_split
from .engine import TrainConfig, predict, train
from .metrics import summary
from .models import count_params

SCALES = {
    "local": dict(base=TrainConfig(backbone="mobilenetv3_large_100", input_size=64, epochs=4, batch_size=64, lr=3e-3,
                                   augment="affine"),
                  lrs=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4], small_lrs=[1e-2, 3e-3, 1e-3, 3e-4]),
    "full": dict(base=TrainConfig(backbone="mobilenetv3_large_100", input_size=64, epochs=12, batch_size=128, lr=3e-3,
                                  augment="affine"),
                 lrs=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4], small_lrs=[3e-2, 1e-2, 3e-3, 1e-3, 3e-4]),
    "tiny": dict(base=TrainConfig(backbone="mobilenetv3_large_100", input_size=32, epochs=1, batch_size=32, lr=3e-3,
                                  augment="affine"),
                 lrs=[3e-3, 3e-4], small_lrs=[3e-3]),
}
GROUPS = ["lr_sweep", "models", "input_size", "augmentation", "preprocessing", "cross_dataset", "optimizers",
          "schedulers", "backbone_lr"]


def run_id(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Runner:
    def __init__(self, cache, out, scale="local", device="cpu", workers=0, weights_dir=None, save_checkpoints=False):
        self.cache, self.out, self.device, self.workers = Path(cache), Path(out), device, workers
        self.S, self.weights_dir, self.save_ckpt = SCALES[scale], weights_dir, save_checkpoints
        self.out.mkdir(parents=True, exist_ok=True)
        self.results_path = self.out / "results.jsonl"
        self.done = {}
        if self.results_path.exists():
            for line in self.results_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.done[r["run_id"]] = r
        self.has_hijja = (self.cache / "hijja_norm_train_y.npy").exists()
        self._data = {}

    def data(self, variant, sets):
        """{'train': (x, y), 'val': (x, y)} for one preprocessing variant and training source(s)."""
        key = (variant, tuple(sets))
        if key not in self._data:
            parts = {}
            for split in ("train", "val"):
                xs, ys = zip(*[load_split(self.cache, f"{s}_{variant}_{split}", mmap=False)[:2] for s in sets])
                parts[split] = (np.concatenate(xs), np.concatenate(ys))
            self._data[key] = parts
        return self._data[key]

    def tests(self, variant):
        out = {"ahcd_test": load_split(self.cache, f"ahcd_{variant}_test")[:2]}
        if self.has_hijja:
            out["hijja_test"] = load_split(self.cache, f"hijja_{variant}_test")[:2]
        return out

    def _append(self, r):
        self.done[r["run_id"]] = r
        with self.results_path.open("a") as f:
            f.write(json.dumps(r) + "\n")

    def finetune(self, group, cfg: TrainConfig, variant="norm", sets=("ahcd",)):
        sets = [s for s in sets if s == "ahcd" or self.has_hijja]
        key = {"kind": "finetune", "variant": variant, "train_on": list(sets), **cfg.as_dict()}
        rid = run_id(key)
        if rid in self.done:
            r = self.done[rid]
            if group not in r["groups"]:
                r["groups"].append(group)
                self._append(r)
            return r
        print(f"[{group}] {cfg.backbone} {cfg.strategy} lr={cfg.lr:g} {cfg.optimizer}/{cfg.scheduler} {cfg.input_size}px "
              f"aug={cfg.augment} data={variant}:{'+'.join(sets)}")
        t0 = time.perf_counter()
        net, hist, info = train(cfg, self.data(variant, sets), len(CLASSES), self.device, self.workers, self.weights_dir)
        r = {"group": group, "groups": [group], "run_id": rid, "config": key, "kind": "finetune", "history": hist, **info,
             "val_acc": max((h["val_acc"] for h in hist), default=0.0), "params": count_params(net),
             "trainable_params": count_params(net, trainable_only=True)}
        if not info["diverged"]:
            for name, (x, y) in self.tests(variant).items():
                p = predict(net, x, cfg.input_size, device=self.device, workers=self.workers)
                r[name] = summary(y, p.argmax(1), len(CLASSES), p)
            if self.save_ckpt:
                import torch
                (self.out / "checkpoints").mkdir(exist_ok=True)
                torch.save({"state": net.state_dict(), "backbone": cfg.backbone, "classes": CLASSES,
                            "input_size": cfg.input_size, "variant": variant}, self.out / "checkpoints" / f"{rid}.pt")
        r["seconds"] = round(time.perf_counter() - t0, 1)
        self._append(r)
        return r

    def best_lr(self, backbone, lrs, **kw):
        rows = [self.finetune("lr_sweep", replace(self.S["base"], backbone=backbone, lr=lr, **kw)) for lr in lrs]
        ok = [r for r in rows if not r.get("diverged")]
        return max(ok, key=lambda r: r["val_acc"])["config"]["lr"] if ok else lrs[len(lrs) // 2]

    def run(self, group):
        S, base = self.S, self.S["base"]
        if group == "lr_sweep":
            self.best_lr(base.backbone, S["lrs"])
            self.best_lr("smallcnn", S["small_lrs"], backbone_lr_mult=1.0)
            return
        lr = self.best_lr(base.backbone, S["lrs"])
        b = replace(base, lr=lr)
        if group == "models":
            self.finetune(group, b)
            self.finetune(group, replace(b, backbone="smallcnn", backbone_lr_mult=1.0,
                                         lr=self.best_lr("smallcnn", S["small_lrs"], backbone_lr_mult=1.0)))
            self.finetune(group, replace(b, backbone=f"scratch:{base.backbone}", backbone_lr_mult=1.0))
            self.finetune(group, replace(b, strategy="frozen", lr=max(lr, 3e-3) * 3))
            for name in ("resnet18d", "efficientnet_b0"):
                self.finetune(group, replace(b, backbone=name))
        elif group == "input_size":
            for s in (32, 64, 96):
                self.finetune(group, replace(b, input_size=s))
        elif group == "augmentation":
            for aug in ("none", "affine", "strong"):
                self.finetune(group, replace(b, augment=aug))
        elif group == "preprocessing":
            for v in ("raw", "norm"):
                self.finetune(group, b, variant=v)
        elif group == "cross_dataset":
            if not self.has_hijja:
                print("cross_dataset: no Hijja in the cache, skipped")
                return
            for sets in (("ahcd",), ("hijja",), ("ahcd", "hijja")):
                self.finetune(group, b, sets=sets)
        elif group == "optimizers":
            for opt, scale in (("sgd", 10.0), ("adam", 1.0), ("adamw", 1.0)):
                self.finetune(group, replace(b, optimizer=opt, lr=lr * scale))
        elif group == "schedulers":
            for sch in ("constant", "cosine", "onecycle"):
                self.finetune(group, replace(b, scheduler=sch))
        elif group == "backbone_lr":                 # glyphs are far from ImageNet: should the backbone move faster?
            for mult in (0.1, 0.3, 1.0):
                self.finetune(group, replace(b, backbone_lr_mult=mult))
        else:
            raise ValueError(f"unknown group {group}; groups: {GROUPS}")
