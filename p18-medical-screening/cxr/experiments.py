"""The experiment plan for pneumonia screening. One row per run in RUNS/results.jsonl; resumable.

  probe groups (frozen backbone, cached features)
    lr_sweep      10 learning rates x 3 optimizers x 3 seeds (linear head)
    backbones     DenseNet-121 (CheXNet's backbone), ResNet18-D/50, EfficientNet-B0, MobileNetV3, ConvNeXt-T
  fine-tune groups
    finetune      frozen / partial / full x 3 learning rates
    imbalance     loss {cross-entropy, class-weighted, focal} x sampler {shuffle, class-balanced}
    image_size    224 vs 320 px          augmentation: none / basic / strong
    optimizers    SGD / Adam / AdamW     schedulers: constant / step / cosine / one-cycle

Selection is on validation AUROC (accuracy rewards predicting the majority class). Every run is
scored on test at thresholds chosen on validation (0.5, Youden, sensitivity >= 95 %), with
sensitivity split by pneumonia subtype (bacterial / viral) and calibration error before and after
temperature scaling.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import CLASSES, load_split
from .engine import TrainConfig, lr_range_test, predict, train
from .metrics import choose_threshold, ece, fit_temperature, summary
from .models import Net, count_params, cpu_latency_ms
from .probe import cached_features, train_head

SCALES = {
    "full": dict(backbones=["densenet121", "resnet18d", "resnet50", "efficientnet_b0", "mobilenetv3_large_100",
                            "convnext_tiny"],
                 probe_backbone="densenet121", probe_size=224,
                 ft=TrainConfig(backbone="densenet121", input_size=224, epochs=10, batch_size=32), sizes=[224, 320],
                 seeds=[0, 1, 2]),
    "local": dict(backbones=["mobilenetv3_large_100", "efficientnet_b0"], probe_backbone="mobilenetv3_large_100",
                  probe_size=160, ft=TrainConfig(backbone="mobilenetv3_large_100", input_size=128, epochs=3, batch_size=16),
                  sizes=[96, 128], seeds=[0, 1]),
    "tiny": dict(backbones=["mobilenetv3_large_100"], probe_backbone="mobilenetv3_large_100", probe_size=64,
                 ft=TrainConfig(backbone="mobilenetv3_large_100", input_size=64, epochs=1, batch_size=8), sizes=[64],
                 seeds=[0]),
}
SWEEP_LRS = [1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
PICK_LRS = [3e-4, 1e-3, 3e-3, 1e-2]
FT_LRS = [1e-3, 3e-4, 1e-4]
GROUPS = ["lr_sweep", "backbones", "lr_finder", "finetune", "imbalance", "image_size", "augmentation", "optimizers",
          "schedulers"]
RULES = ("0.5", "youden", "sens95")


def run_id(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def score(prob_val, y_val, prob_test, y_test, subtypes_test, logits_val=None, logits_test=None):
    """Thresholds from validation, everything else on test."""
    thr = {r: choose_threshold(y_val, prob_val[:, 1], r) for r in RULES}
    out = {"val": summary(y_val, prob_val[:, 1], thr), "test": summary(y_test, prob_test[:, 1], thr)}
    st = np.asarray(subtypes_test)
    out["test_by_subtype"] = {}
    for sub in ("bacteria", "virus"):
        m = st == sub
        if m.any():
            out["test_by_subtype"][sub] = {r: float(np.mean(prob_test[m, 1] >= thr[r])) for r in RULES}
            out["test_by_subtype"][sub]["n"] = int(m.sum())
    out["calibration"] = {"ece_test": ece(y_test, prob_test[:, 1])}
    if logits_val is not None:
        T = fit_temperature(logits_val, y_val)
        z = logits_test / T
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out["calibration"].update(temperature=T, ece_test_scaled=ece(y_test, p[:, 1]))
    return out


class Runner:
    def __init__(self, cache, out, scale="full", device="cpu", workers=0, weights_dir=None, save_checkpoints=False):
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
        self.meta = {s: load_split(self.cache, s)[2] for s in ("train", "val", "test")}

    def _append(self, r):
        self.done[r["run_id"]] = r
        with self.results_path.open("a") as f:
            f.write(json.dumps(r) + "\n")

    def _record(self, group, key, fn):
        rid = run_id(key)
        if rid in self.done:
            r = self.done[rid]
            if group not in r["groups"]:
                r["groups"].append(group)
                self._append(r)
            return r
        t0 = time.perf_counter()
        r = {"group": group, "groups": [group], "run_id": rid, "config": key, **fn()}
        r["seconds"] = round(time.perf_counter() - t0, 1)
        self._append(r)
        return r

    # ---- probe ---------------------------------------------------------------------------
    def feats(self, backbone):
        return cached_features(self.cache, ["train", "val", "test"], backbone, self.S["probe_size"], self.device,
                               self.workers, self.weights_dir, self.out / "features")

    def probe(self, group, backbone, lr, optimizer="adam", seed=0, epochs=30, tag=None):
        key = {"kind": "probe", "backbone": backbone, "size": self.S["probe_size"], "lr": lr, "optimizer": optimizer,
               "seed": seed, "epochs": epochs, "tag": tag}

        def fn():
            import torch
            F = self.feats(backbone)
            head, _, div = train_head(*F["train"], 2, lr, optimizer, epochs, seed=seed)
            if div:
                return {"kind": "probe", "diverged": True, "val_auroc": 0.0}
            with torch.no_grad():
                lv = head(torch.from_numpy(F["val"][0].astype(np.float32))).numpy()
                lt = head(torch.from_numpy(F["test"][0].astype(np.float32))).numpy()
            sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)  # noqa: E731
            sc = score(sm(lv), F["val"][1], sm(lt), F["test"][1], self.meta["test"]["subtypes"], lv, lt)
            return {"kind": "probe", "diverged": False, "val_auroc": sc["val"]["auroc"], **sc}
        return self._record(group, key, fn)

    # ---- fine-tune -----------------------------------------------------------------------
    def data(self):
        if not hasattr(self, "_data"):
            self._data = {s: load_split(self.cache, s)[:2] for s in ("train", "val", "test")}
        return self._data

    def finetune(self, group, cfg: TrainConfig):
        key = {"kind": "finetune", **cfg.as_dict()}

        def fn():
            D = self.data()
            print(f"[{group}] {cfg.backbone} {cfg.strategy} lr={cfg.lr:g} {cfg.optimizer}/{cfg.scheduler} {cfg.input_size}px "
                  f"loss={cfg.loss} sampler={cfg.sampler} aug={cfg.augment}")
            net, hist, info = train(cfg, {"train": D["train"], "val": D["val"]}, 2, self.device, self.workers, self.weights_dir)
            r = {"kind": "finetune", "history": hist, **info, "trainable_params": count_params(net, trainable_only=True),
                 "val_auroc": max((h["val_auroc"] for h in hist if np.isfinite(h["val_auroc"])), default=0.0)}
            if not info["diverged"]:
                lv = predict(net, D["val"][0], cfg.input_size, device=self.device, workers=self.workers, logits_out=True)
                lt = predict(net, D["test"][0], cfg.input_size, device=self.device, workers=self.workers, logits_out=True)
                sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)  # noqa: E731
                r.update(score(sm(lv), D["val"][1], sm(lt), D["test"][1], self.meta["test"]["subtypes"], lv, lt))
                if self.save_ckpt:
                    import torch
                    (self.out / "checkpoints").mkdir(exist_ok=True)
                    torch.save({"state": net.state_dict(), "backbone": cfg.backbone, "classes": CLASSES,
                                "input_size": cfg.input_size, "thresholds": {k: v["threshold"] for k, v in
                                                                             r["test"].items() if k.startswith("at_")}},
                               self.out / "checkpoints" / f"{run_id(key)}.pt")
            return r
        return self._record(group, key, fn)

    def best(self, group, filt=None):
        rows = [r for r in self.done.values() if group in r["groups"] and not r.get("diverged") and (filt is None or filt(r))]
        return max(rows, key=lambda r: r["val_auroc"]) if rows else None

    def _ft_lr(self):
        b = self.best("finetune", lambda r: r["config"].get("strategy") == "full")
        return b["config"]["lr"] if b else 3e-4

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
                rows = [self.probe(group, b, lr, "adam", 0) for lr in PICK_LRS]
                lr = PICK_LRS[int(np.argmax([r["val_auroc"] for r in rows]))]
                for s in S["seeds"]:
                    self.probe(group, b, lr, "adam", s, tag="picked")
                self._record(group, {"kind": "backbone_info", "backbone": b}, lambda b=b: {
                    "kind": "backbone_info", "val_auroc": 0.0, "params_m": count_params(Net(b, 2, pretrained=False)) / 1e6,
                    "cpu_ms_224": cpu_latency_ms(Net(b, 2, pretrained=False), 224)})
        elif group == "lr_finder":
            cfg = replace(S["ft"], strategy="full")
            self._record(group, {"kind": "lr_finder", **cfg.as_dict()}, lambda: {
                "kind": "lr_finder", "val_auroc": 0.0, **lr_range_test(cfg, self.data(), 2, self.device, self.workers,
                                                                       self.weights_dir)})
        elif group == "finetune":
            for strat in ("frozen", "partial", "full"):
                for lr in FT_LRS:
                    self.finetune(group, replace(S["ft"], strategy=strat, lr=lr * (10 if strat == "frozen" else 1)))
        else:
            base = replace(S["ft"], strategy="full", lr=self._ft_lr())
            if group == "imbalance":
                for loss in ("ce", "weighted", "focal"):
                    for sampler in ("none", "balanced"):
                        self.finetune(group, replace(base, loss=loss, sampler=sampler))
            elif group == "image_size":
                for s in S["sizes"]:
                    self.finetune(group, replace(base, input_size=s))
            elif group == "augmentation":
                for aug in ("none", "basic", "strong"):
                    self.finetune(group, replace(base, augment=aug))
            elif group == "optimizers":
                for opt, scale in (("sgd", 10.0), ("adam", 1.0), ("adamw", 1.0)):
                    self.finetune(group, replace(base, optimizer=opt, lr=base.lr * scale))
            elif group == "schedulers":
                for sch in ("constant", "step", "cosine", "onecycle"):
                    self.finetune(group, replace(base, scheduler=sch))
            else:
                raise ValueError(f"unknown group {group}; groups: {GROUPS}")
