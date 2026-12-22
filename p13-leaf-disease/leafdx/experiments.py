"""The experiment plan: what is varied, and how each run is scored.

Every run is one row in RUNS/results.jsonl (config + metrics), keyed by a hash of its config:
re-running skips finished runs (a Colab session can die and resume), and a config shared by two
groups is trained once.

  probe groups (frozen backbone, cached features: seconds per run)
    lr_sweep         10 learning rates x 3 optimizers x 3 seeds, one backbone
    backbones        4-6 backbones, each with its LR picked on validation, 3 seeds
    data_efficiency  2 % .. 100 % of the training images per class, CNN head vs classical kNN
    few_shot_field   k = 0..20 field photos per class added to training -> field accuracy
  fine-tune groups (images through the network: minutes per run)
    lr_finder        Smith's LR range test, compared with the sweep's best LR
    finetune         frozen / partial / full x 3 learning rates
    schedulers       constant / step / cosine / one-cycle        (at the best full-fine-tune LR)
    optimizers       SGD / Adam / AdamW                          (each at its usual LR scale)
    augmentation     none / basic / strong -> lab test vs field
    regularisation   label smoothing 0.1, layer-wise LR decay 0.75
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import load_split
from .engine import TrainConfig, lr_range_test, predict, train
from .metrics import summary
from .models import Net, count_params, cpu_latency_ms
from .probe import cached_features, head_proba, train_head

SCALES = {
    # what the README's CPU runs used (300 images per class, 2 CPU cores)
    "local": dict(backbones=["mobilenetv3_large_100", "efficientnet_b0", "resnet18d", "resnet50"],
                  probe_backbone="efficientnet_b0", probe_size=224,
                  ft=TrainConfig(backbone="mobilenetv3_large_100", input_size=160, epochs=6, batch_size=32),
                  seeds=[0, 1, 2]),
    # Colab / Kaggle GPU, the full 18k images
    "full": dict(backbones=["mobilenetv3_large_100", "efficientnet_b0", "resnet18d", "resnet50", "convnext_tiny",
                            "vit_small_patch16_224"],
                 probe_backbone="efficientnet_b0", probe_size=224,
                 ft=TrainConfig(backbone="efficientnet_b0", input_size=224, epochs=10, batch_size=64),
                 seeds=[0, 1, 2]),
    # smoke test / unit tests: one small backbone, small images, one epoch
    "tiny": dict(backbones=["mobilenetv3_large_100"], probe_size=64,
                 probe_backbone="mobilenetv3_large_100",
                 ft=TrainConfig(backbone="mobilenetv3_large_100", input_size=64, epochs=1, batch_size=16),
                 seeds=[0]),
}
SWEEP_LRS = [1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
PICK_LRS = [3e-4, 1e-3, 3e-3, 1e-2]
FT_LRS = [3e-3, 1e-3, 3e-4]
GROUPS = ["lr_sweep", "backbones", "data_efficiency", "few_shot_field", "lr_finder", "finetune", "schedulers",
          "optimizers", "augmentation", "regularisation"]


def run_id(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Runner:
    def __init__(self, cache, out, scale="local", device="cpu", workers=0, weights_dir=None, save_checkpoints=False):
        self.cache, self.out, self.device, self.workers = Path(cache), Path(out), device, workers
        self.scale, self.S, self.weights_dir, self.save_ckpt = scale, SCALES[scale], weights_dir, save_checkpoints
        self.out.mkdir(parents=True, exist_ok=True)
        self.results_path = self.out / "results.jsonl"
        self.done = {}
        if self.results_path.exists():
            for line in self.results_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.done[r["run_id"]] = r
        _, _, self.classes = load_split(self.cache, "pv_train")
        self.has_field = (self.cache / "field_x.npy").exists()
        self.splits = ["pv_train", "pv_val", "pv_test"] + (["field"] if self.has_field else [])

    # ---- bookkeeping -----------------------------------------------------------------------
    def _record(self, group, key, fn):
        rid = run_id(key)
        if rid in self.done:
            r = dict(self.done[rid])
            if group not in r.setdefault("groups", [r["group"]]):
                r["groups"].append(group)
                self._append(r)
            return r
        t0 = time.perf_counter()
        r = {"group": group, "groups": [group], "run_id": rid, "config": key, **fn(), "seconds": round(time.perf_counter() - t0, 1)}
        self._append(r)
        return r

    def _append(self, r):
        self.done[r["run_id"]] = r
        with self.results_path.open("a") as f:
            f.write(json.dumps(r) + "\n")

    def best(self, group, kind_filter=None, key="val_acc"):
        rows = [r for r in self.done.values() if group in r.get("groups", [r["group"]]) and (kind_filter is None or kind_filter(r))]
        rows = [r for r in rows if not r.get("diverged")]
        return max(rows, key=lambda r: r[key]) if rows else None

    def _score(self, proba_by_split, ys):
        out = {}
        for s, p in proba_by_split.items():
            out[s] = summary(ys[s], p.argmax(1), len(self.classes), p)
        return out

    # ---- probe runs ------------------------------------------------------------------------
    def feats(self, backbone):
        return cached_features(self.cache, self.splits, backbone, self.S["probe_size"], self.device, self.workers,
                               self.weights_dir, self.out / "features")

    def probe(self, group, backbone, lr, optimizer="adam", seed=0, epochs=30, train_idx=None, extra_train=None, tag=None):
        F = self.feats(backbone)
        key = {"kind": "probe", "backbone": backbone, "size": self.S["probe_size"], "lr": lr, "optimizer": optimizer,
               "seed": seed, "epochs": epochs, "tag": tag}

        def fn():
            Ftr, ytr = F["pv_train"]
            w = None
            if train_idx is not None:
                Ftr, ytr = Ftr[train_idx], ytr[train_idx]
            if extra_train is not None:                       # few-shot field images, up-weighted
                Fx, yx, wx = extra_train
                w = np.concatenate([np.ones(len(ytr)), wx])
                Ftr, ytr = np.concatenate([Ftr, Fx]), np.concatenate([ytr, yx])
            head, hist, div = train_head(Ftr, ytr, len(self.classes), lr, optimizer, epochs, seed=seed,
                                         eval_sets={"val": F["pv_val"]}, sample_weight=w)
            res = {"kind": "probe", "diverged": div, "val_acc": hist[-1]["val"] if hist else 0.0,
                   "val_curve": [h["val"] for h in hist], "n_train": int(len(ytr))}
            if not div:
                pb = {s: head_proba(head, F[s][0]) for s in F if s != "pv_train"}
                sc = self._score(pb, {s: F[s][1] for s in pb})
                res.update(test=sc["pv_test"], val=sc["pv_val"], **({"field": sc["field"]} if "field" in sc else {}))
            return res
        return self._record(group, key, fn)

    # ---- fine-tune runs --------------------------------------------------------------------
    def data(self):
        if not hasattr(self, "_data"):
            self._data = {s: load_split(self.cache, s)[:2] for s in self.splits}
            self._data["train"], self._data["val"] = self._data["pv_train"], self._data["pv_val"]
        return self._data

    def finetune(self, group, cfg: TrainConfig):
        key = {"kind": "finetune", **cfg.as_dict()}

        def fn():
            D = self.data()
            print(f"[{group}] {cfg.backbone} {cfg.strategy} lr={cfg.lr:g} {cfg.optimizer} {cfg.scheduler} aug={cfg.augment} "
                  f"ls={cfg.label_smoothing} ld={cfg.layer_decay}")
            net, hist, info = train(cfg, D, len(self.classes), self.device, self.workers, self.weights_dir)
            res = {"kind": "finetune", "history": hist, **info,
                   "val_acc": max(h["val_acc"] for h in hist) if hist else 0.0,
                   "trainable_params": count_params(net, trainable_only=True)}
            if not info["diverged"]:
                pb = {s: predict(net, D[s][0], cfg.input_size, device=self.device, workers=self.workers)
                      for s in self.splits if s != "pv_train"}
                sc = self._score(pb, {s: D[s][1] for s in pb})
                res.update(test=sc["pv_test"], **({"field": sc["field"]} if "field" in sc else {}))
                if self.save_ckpt:
                    import torch
                    (self.out / "checkpoints").mkdir(exist_ok=True)
                    torch.save({"state": net.state_dict(), "backbone": cfg.backbone, "classes": self.classes,
                                "input_size": cfg.input_size}, self.out / "checkpoints" / f"{run_id(key)}.pt")
            return res
        return self._record(group, key, fn)

    # ---- the groups ------------------------------------------------------------------------
    def run(self, group):
        S = self.S
        bb = S["probe_backbone"]
        if group == "lr_sweep":
            for opt in ("sgd", "adam", "adamw"):
                for lr in SWEEP_LRS:
                    for s in S["seeds"]:
                        self.probe(group, bb, lr, opt, s)
        elif group == "backbones":
            for b in S["backbones"]:
                for lr in PICK_LRS:
                    self.probe(group, b, lr, "adam", 0)
                lr = max(PICK_LRS, key=lambda v: self.done[run_id(self._pkey(b, v, "adam", 0))]["val_acc"])
                for s in S["seeds"]:
                    self.probe(group, b, lr, "adam", s, tag="picked")
                self._backbone_info(b)
        elif group == "data_efficiency":
            lr = self._picked_lr(bb)
            F = self.feats(bb)
            y = F["pv_train"][1]
            for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
                for s in S["seeds"]:
                    idx = _subsample(y, frac, s)
                    self.probe(group, bb, lr, "adam", s, train_idx=idx, tag=f"frac={frac}")
                    self._classical_frac(group, frac, s, idx)
        elif group == "few_shot_field":
            if not self.has_field:
                print("few_shot_field: no field split in the cache, skipped")
                return
            self._few_shot(group, bb)
        elif group == "lr_finder":
            self._lr_finder(group)
        elif group == "finetune":
            for strat in ("frozen", "partial", "full"):
                for lr in FT_LRS:
                    self.finetune(group, replace(S["ft"], strategy=strat, lr=lr))
        else:
            lr = self._ft_lr()
            base = replace(S["ft"], strategy="full", lr=lr)
            if group == "schedulers":
                for sch in ("constant", "step", "cosine", "onecycle"):
                    self.finetune(group, replace(base, scheduler=sch))
            elif group == "optimizers":
                for opt, scale in (("sgd", 10.0), ("adam", 1.0), ("adamw", 1.0)):
                    self.finetune(group, replace(base, optimizer=opt, lr=lr * scale))
            elif group == "augmentation":
                for aug in ("none", "basic", "strong"):
                    self.finetune(group, replace(base, augment=aug))
            elif group == "regularisation":
                self.finetune(group, base)
                self.finetune(group, replace(base, label_smoothing=0.1))
                self.finetune(group, replace(base, layer_decay=0.75))
            else:
                raise ValueError(f"unknown group {group}; groups: {GROUPS}")

    # ---- helpers ---------------------------------------------------------------------------
    def _pkey(self, b, lr, opt, seed, epochs=30, tag=None):
        return {"kind": "probe", "backbone": b, "size": self.S["probe_size"], "lr": lr, "optimizer": opt, "seed": seed,
                "epochs": epochs, "tag": tag}

    def _picked_lr(self, b):
        rows = [self.done.get(run_id(self._pkey(b, lr, "adam", 0))) for lr in PICK_LRS]
        if not all(rows):
            for lr in PICK_LRS:
                self.probe("backbones", b, lr, "adam", 0)
            rows = [self.done[run_id(self._pkey(b, lr, "adam", 0))] for lr in PICK_LRS]
        return PICK_LRS[int(np.argmax([r["val_acc"] for r in rows]))]

    def _ft_lr(self):
        b = self.best("finetune", lambda r: r["config"].get("strategy") == "full")
        if b is None:
            print("  (finetune group not run yet: using lr = 1e-3 for the full fine-tune)")
            return 1e-3
        return b["config"]["lr"]

    def _backbone_info(self, b):
        key = {"kind": "backbone_info", "backbone": b}

        def fn():
            net = Net(b, len(self.classes), pretrained=False)
            return {"kind": "backbone_info", "params_m": count_params(net) / 1e6, "feature_dim": net.feature_dim,
                    "cpu_ms_224": cpu_latency_ms(net, 224), "val_acc": 0.0}
        self._record("backbones", key, fn)

    def _classical_frac(self, group, frac, seed, idx):
        base = self.out.parent / "baseline" if (self.out.parent / "baseline").exists() else self.out / "baseline"
        f_tr, f_te = base / "features_pv_train_all.npy", base / "features_pv_test_all.npy"
        if not f_tr.exists():
            return
        key = {"kind": "classical_frac", "frac": frac, "seed": seed}

        def fn():
            from .classical import FEATURE_SETS, KNN, select
            Ftr, Fte = np.load(f_tr), np.load(f_te)
            y = self.data()["pv_train"][1]
            yte = self.data()["pv_test"][1]
            cols = FEATURE_SETS["colour+texture"]
            k = min(5, max(1, len(idx) // len(self.classes)))
            m = KNN(k, "euclidean").fit(select(Ftr[idx], cols), y[idx])
            return {"kind": "classical_frac", "val_acc": 0.0, "test": {"accuracy": float((m.predict(select(Fte, cols)) == yte).mean())}}
        self._record(group, key, fn)

    def _few_shot(self, group, bb):
        lr = self._picked_lr(bb)
        F = self.feats(bb)
        Ff, yf = F["field"]
        n_pv = np.bincount(F["pv_train"][1], minlength=len(self.classes))
        for k in (0, 1, 3, 5, 10, 20):
            for s in range(5):
                rng = np.random.default_rng(100 + s)
                adapt, test = [], []
                for c in np.unique(yf):
                    idx = rng.permutation(np.where(yf == c)[0])
                    adapt += list(idx[:k])
                    test += list(idx[k:])
                adapt, test = np.array(adapt, int), np.array(test, int)
                key = {"kind": "few_shot", "backbone": bb, "k": k, "seed": s, "lr": lr}

                def fn(adapt=adapt, test=test, k=k, s=s):
                    extra = None
                    if k:                                     # each field photo weighs like n_pv/k lab photos / 4
                        w = np.array([n_pv[c] / k / 4 for c in yf[adapt]])
                        extra = (Ff[adapt], yf[adapt], w)
                    Ftr, ytr = F["pv_train"]
                    if extra is not None:
                        Ftr, ytr = np.concatenate([Ftr, extra[0]]), np.concatenate([ytr, extra[1]])
                        sw = np.concatenate([np.ones(len(F["pv_train"][1])), extra[2]])
                    else:
                        sw = None
                    head, _, _ = train_head(Ftr, ytr, len(self.classes), lr, "adam", 30, seed=s, sample_weight=sw)
                    p = head_proba(head, Ff[test])
                    pt = head_proba(head, F["pv_test"][0])
                    return {"kind": "few_shot", "val_acc": 0.0,
                            "field": summary(yf[test], p.argmax(1), len(self.classes), p),
                            "test": summary(F["pv_test"][1], pt.argmax(1), len(self.classes), pt)}
                self._record(group, key, fn)

    def _lr_finder(self, group):
        cfg = replace(self.S["ft"], strategy="full")
        key = {"kind": "lr_finder", **cfg.as_dict()}

        def fn():
            r = lr_range_test(cfg, self.data(), len(self.classes), self.device, self.workers, self.weights_dir)
            return {"kind": "lr_finder", "val_acc": 0.0, **r}
        self._record(group, key, fn)


def _subsample(y, frac, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        idx += list(rng.permutation(ii)[:max(1, int(round(frac * len(ii))))])
    return np.array(sorted(idx))
