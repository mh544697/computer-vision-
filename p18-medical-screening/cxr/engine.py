"""Training, evaluation and the learning-rate range test.

Everything a run can change is in TrainConfig, so an experiment is a list of configs and the
results table has one row per config. Images come from the uint8 cache; augmentation runs on
uint8 tensors (torchvision.transforms.v2), so there is no JPEG decoding per epoch.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from .metrics import roc_auc
from .models import Net, param_groups, set_strategy


@dataclass
class TrainConfig:
    backbone: str = "densenet121"
    strategy: str = "full"              # frozen | partial | full
    lr: float = 1e-3                    # head LR; the backbone gets lr * backbone_lr_mult
    backbone_lr_mult: float = 0.1
    layer_decay: float | None = None
    optimizer: str = "adamw"            # sgd | adam | adamw
    weight_decay: float = 1e-4
    scheduler: str = "cosine"           # constant | step | cosine | onecycle
    warmup_epochs: float = 0.5
    epochs: int = 8
    batch_size: int = 32
    input_size: int = 224
    augment: str = "basic"              # none | basic | strong
    loss: str = "ce"                    # ce | weighted | focal
    sampler: str = "none"               # none | balanced
    label_smoothing: float = 0.0
    drop: float = 0.2
    seed: int = 0
    amp: bool = True
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


# ---- data -------------------------------------------------------------------------------------
def make_transform(kind, size, mean, std, train):
    """X-ray augmentation. No flips: the heart is on the patient's left, and a flipped film is another anatomy."""
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    if not train or kind == "none":
        return T.Compose([T.Resize(size, antialias=True), T.CenterCrop(size)] + norm)
    base = [T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True), T.RandomRotation(7),
            T.ColorJitter(brightness=0.15, contrast=0.15)]
    if kind == "basic":
        return T.Compose(base + norm)
    if kind == "strong":
        return T.Compose(base + [T.RandomAffine(0, translate=(0.05, 0.05), shear=5),
                                 T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.3)] + norm +
                         [T.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0)])
    raise ValueError(f"unknown augmentation {kind}")


class ArrayDataset(Dataset):
    def __init__(self, x, y, transform):
        self.x, self.y, self.tf = x, np.asarray(y), transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        a = np.array(self.x[i])                                               # copy: the cache is read-only
        img = torch.from_numpy(a)[None].expand(3, -1, -1).contiguous() if a.ndim == 2 else torch.from_numpy(a).permute(2, 0, 1)
        return self.tf(img), int(self.y[i])


def loader(x, y, tf, batch, shuffle, workers=0, device="cpu", seed=0, balanced=False):
    g = torch.Generator()
    g.manual_seed(seed)
    sampler = None
    if balanced:                                   # each class drawn equally often (with replacement)
        y = np.asarray(y)
        w = 1.0 / np.bincount(y)[y]
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(y), True, g)
        shuffle = False
    return DataLoader(ArrayDataset(x, y, tf), batch_size=batch, shuffle=shuffle, sampler=sampler, num_workers=workers,
                      pin_memory=device == "cuda", drop_last=(shuffle or balanced) and len(y) > batch, generator=g,
                      persistent_workers=workers > 0)


class FocalLoss(nn.Module):
    """Lin et al. 2017: down-weights easy examples; alpha = per-class weights."""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, y):
        logp = torch.log_softmax(logits.float(), 1).gather(1, y[:, None])[:, 0]
        loss = -(1 - logp.exp()) ** self.gamma * logp
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[y]
        return loss.mean()


def make_loss(cfg, ytr):
    counts = np.bincount(np.asarray(ytr), minlength=2).astype(float)
    w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
    if cfg.loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if cfg.loss == "weighted":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    if cfg.loss == "focal":
        return FocalLoss(2.0, w)
    raise ValueError(f"unknown loss {cfg.loss}")


# ---- optimisation ----------------------------------------------------------------------------
def make_optimizer(cfg, net):
    groups = param_groups(net, cfg.lr, cfg.weight_decay, cfg.backbone_lr_mult, cfg.layer_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True)
    if cfg.optimizer == "adam":
        for g in groups:                     # Adam's L2 is not decoupled: keep it small and comparable
            g["weight_decay"] = 0.0
        return torch.optim.Adam(groups, lr=cfg.lr)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    raise ValueError(f"unknown optimizer {cfg.optimizer}")


def lr_factor(cfg, step, total):
    """Multiplier of each group's base LR at a given step."""
    warm = int(cfg.warmup_epochs * total / max(cfg.epochs, 1))
    if cfg.scheduler == "onecycle":          # 30 % up from lr/25, then cosine down to lr/1e4
        up = max(1, int(0.3 * total))
        if step < up:
            return 1 / 25 + (1 - 1 / 25) * step / up
        p = (step - up) / max(1, total - up)
        return 1e-4 + (1 - 1e-4) * 0.5 * (1 + math.cos(math.pi * p))
    if step < warm:
        return (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    if cfg.scheduler == "constant":
        return 1.0
    if cfg.scheduler == "step":
        return 0.1 ** (int(p >= 0.6) + int(p >= 0.85))
    if cfg.scheduler == "cosine":
        return 0.5 * (1 + math.cos(math.pi * p))
    raise ValueError(f"unknown scheduler {cfg.scheduler}")


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(net, x, size, batch=64, device="cpu", workers=0, tta=False, logits_out=False):
    """Class probabilities (N, C) (or raw logits) for uint8 images (N, H, W[, 3])."""
    net.eval().to(device)
    tf = make_transform("none", size, net.mean, net.std, train=False)
    out = []
    for xb, _ in loader(x, np.zeros(len(x), int), tf, batch, False, workers, device):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = net(xb).float()
            if tta:
                logits = (logits + net(torch.flip(xb, dims=[3])).float()) / 2
        out.append(logits.cpu() if logits_out else torch.softmax(logits, 1).cpu())
    return torch.cat(out).numpy()


def train(cfg: TrainConfig, data, n_classes, device="cpu", workers=0, weights_dir=None, log=print):
    """data: {"train": (x, y), "val": (x, y)}. Returns (net with the best-val weights, history)."""
    seed_everything(cfg.seed)
    net = set_strategy(Net(cfg.backbone, n_classes, True, cfg.drop, weights_dir), cfg.strategy).to(device)
    tr_tf = make_transform(cfg.augment, cfg.input_size, net.mean, net.std, train=True)
    xtr, ytr = data["train"]
    dl = loader(xtr, ytr, tr_tf, cfg.batch_size, True, workers, device, cfg.seed, balanced=cfg.sampler == "balanced")
    opt = make_optimizer(cfg, net)
    base = [g["lr"] for g in opt.param_groups]
    total = cfg.epochs * len(dl)
    loss_fn = make_loss(cfg, ytr)
    if hasattr(loss_fn, "weight") and loss_fn.weight is not None:
        loss_fn = loss_fn.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device == "cuda")
    hist, best, best_state, step = [], -1.0, None, 0
    t0 = time.perf_counter()
    for ep in range(cfg.epochs):
        net.train()
        tl, n = 0.0, 0
        for xb, yb in dl:
            f = lr_factor(cfg, step, total)
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * f
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=cfg.amp and device == "cuda"):
                loss = loss_fn(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if not math.isfinite(loss.item()):
                log(f"  epoch {ep + 1}: loss diverged (lr too high?)")
                hist.append({"epoch": ep + 1, "train_loss": float("nan"), "val_acc": 0.0, "val_loss": float("nan")})
                return net, hist, {"diverged": True, "seconds": time.perf_counter() - t0}
            tl += loss.item() * len(yb)
            n += len(yb)
            step += 1
        xva, yva = data["val"]
        p = predict(net, xva, cfg.input_size, device=device, workers=workers)
        va = float((p.argmax(1) == yva).mean())
        vauc = roc_auc(yva, p[:, 1])
        vl = float(-np.mean(np.log(np.clip(p[np.arange(len(yva)), yva], 1e-12, 1))))
        hist.append({"epoch": ep + 1, "train_loss": tl / max(n, 1), "val_acc": va, "val_auroc": vauc, "val_loss": vl,
                     "lr": base[0] * lr_factor(cfg, max(step - 1, 0), total)})
        log(f"  epoch {ep + 1}/{cfg.epochs}: train loss {tl / max(n, 1):.3f}  val acc {va:.3f}  AUROC {vauc:.3f}")
        score = vauc if np.isfinite(vauc) else va                 # imbalance: select on AUROC, not accuracy
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist, {"diverged": False, "seconds": time.perf_counter() - t0,
                       "best_epoch": int(np.argmax([h["val_auroc"] if np.isfinite(h["val_auroc"]) else h["val_acc"]
                                                    for h in hist])) + 1}


def lr_range_test(cfg: TrainConfig, data, n_classes, device="cpu", workers=0, weights_dir=None,
                  start=1e-6, end=1.0, iters=100):
    """Smith's LR range test: raise the LR exponentially for `iters` steps, record the smoothed
    loss, stop when it explodes. Suggestion: the LR of the steepest descent of the loss."""
    seed_everything(cfg.seed)
    net = set_strategy(Net(cfg.backbone, n_classes, True, cfg.drop, weights_dir), cfg.strategy).to(device)
    tf = make_transform(cfg.augment, cfg.input_size, net.mean, net.std, train=True)
    xtr, ytr = data["train"]
    dl = loader(xtr, ytr, tf, cfg.batch_size, True, workers, device, cfg.seed, balanced=cfg.sampler == "balanced")
    opt = make_optimizer(cfg, net)
    scales = [g.get("lr_scale", 1.0) for g in opt.param_groups]
    loss_fn = make_loss(cfg, ytr)
    lrs, losses, avg, best = [], [], 0.0, float("inf")
    it = iter(dl)
    net.train()
    for i in range(iters):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(dl)
            xb, yb = next(it)
        lr = start * (end / start) ** (i / (iters - 1))
        for g, s in zip(opt.param_groups, scales):
            g["lr"] = lr * s
        xb, yb = xb.to(device), yb.to(device)
        loss = loss_fn(net(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        avg = 0.9 * avg + 0.1 * loss.item()
        sm = avg / (1 - 0.9 ** (i + 1))
        lrs.append(lr)
        losses.append(sm)
        best = min(best, sm)
        if not math.isfinite(sm) or sm > 4 * best and i > 10:
            break
    lg = np.log10(lrs)
    d = np.gradient(np.array(losses), lg)
    k = int(np.argmin(d[: max(2, int(0.9 * len(d)))]))
    return {"lr": lrs, "loss": losses, "suggested_lr": float(lrs[k]),
            "min_loss_lr": float(lrs[int(np.argmin(losses))])}
