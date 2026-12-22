"""Frozen backbone = fixed features: compute them once, then every head experiment is cheap.

With the backbone frozen (the brief's Week 12 recipe), the network's output for an image never
changes, so a sweep over learning rates, optimizers, seeds or training-set sizes only retrains
the last linear layer. Caching the 1280/2048-d features turns a 30-minute GPU sweep into
seconds on a CPU, which is what makes the large grids in this project affordable.
(Augmentation is the one thing this cannot do: it needs the images. Those runs use engine.train.)
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .engine import loader, make_transform, seed_everything
from .models import Net


@torch.no_grad()
def extract(net: Net, x, size, batch=64, device="cpu", workers=0):
    net.eval().to(device)
    tf = make_transform("none", size, net.mean, net.std, train=False)
    out = []
    for xb, _ in loader(x, np.zeros(len(x), int), tf, batch, False, workers, device):
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            out.append(net.backbone(xb.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


def cached_features(cache_dir, splits, backbone, size, device="cpu", workers=0, weights_dir=None, out_dir=None):
    """{split: (features, labels)}; computed once per (backbone, size, split) and stored as .npy."""
    from .data import load_split
    out_dir = Path(out_dir or Path(cache_dir) / "features")
    out_dir.mkdir(parents=True, exist_ok=True)
    net, res = None, {}
    for s in splits:
        f = out_dir / f"{backbone}_{size}_{s}.npy"
        x, y, _ = load_split(cache_dir, s)
        if not f.exists():
            if net is None:
                net = Net(backbone, 2, pretrained=True, weights_dir=weights_dir)
            t0 = time.perf_counter()
            np.save(f, extract(net, x, size, device=device, workers=workers))
            print(f"  features {backbone} {size}px {s}: {len(y)} images in {time.perf_counter() - t0:.0f} s")
        res[s] = (np.load(f), y)
    return res


WD_DEFAULT = {"sgd": 1e-4, "adam": 0.0, "adamw": 1e-2}     # L2 for SGD, none for Adam, decoupled for AdamW


def train_head(Ftr, ytr, n_classes, lr, optimizer="adam", epochs=30, batch=64, weight_decay=None, seed=0,
               label_smoothing=0.0, scheduler="cosine", eval_sets=None, sample_weight=None):
    """A linear head on fixed features, trained like the network's head would be.
    Returns (W, b), history of eval accuracies per epoch, diverged flag."""
    seed_everything(seed)
    X = torch.from_numpy(np.asarray(Ftr, np.float32))
    Y = torch.from_numpy(np.asarray(ytr, np.int64))
    head = nn.Linear(X.shape[1], n_classes)
    weight_decay = WD_DEFAULT[optimizer] if weight_decay is None else weight_decay
    if optimizer == "sgd":
        opt = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adamw":
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")
    W8 = torch.ones(len(Y)) if sample_weight is None else torch.as_tensor(sample_weight, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(Y) / batch)
    hist, step, diverged = [], 0, False
    for ep in range(epochs):
        perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), batch):
            idx = perm[i:i + batch]
            f = 0.5 * (1 + math.cos(math.pi * step / steps)) if scheduler == "cosine" else 1.0
            for pg in opt.param_groups:
                pg["lr"] = lr * f
            loss = (loss_fn(head(X[idx]), Y[idx]) * W8[idx]).sum() / W8[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        if not torch.isfinite(loss):
            diverged = True
            break
        if eval_sets:
            with torch.no_grad():
                hist.append({k: float((head(torch.from_numpy(np.asarray(F, np.float32))).argmax(1).numpy() == y).mean())
                             for k, (F, y) in eval_sets.items()})
    return head, hist, diverged


@torch.no_grad()
def head_proba(head, F):
    return torch.softmax(head(torch.from_numpy(np.asarray(F, np.float32))), 1).numpy()
