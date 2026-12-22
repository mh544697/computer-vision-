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

from .models import Net, param_groups, set_strategy


@dataclass
class TrainConfig:
    backbone: str = "mobilenetv3_large_100"
    strategy: str = "full"              # frozen | partial | full
    lr: float = 1e-3                    # head LR; the backbone gets lr * backbone_lr_mult
    backbone_lr_mult: float = 0.1
    layer_decay: float | None = None
    optimizer: str = "adamw"            # sgd | adam | adamw
    weight_decay: float = 1e-4
    scheduler: str = "cosine"           # constant | step | cosine | onecycle
    warmup_epochs: float = 0.5
    epochs: int = 5
    batch_size: int = 64
    input_size: int = 64
    augment: str = "affine"             # none | affine | strong
    label_smoothing: float = 0.0
    drop: float = 0.2
    seed: int = 0
    amp: bool = True
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


# ---- data -------------------------------------------------------------------------------------
class RandomThickness(torch.nn.Module):
    """Thicker or thinner strokes (pens differ): a 3x3 max or min filter on the uint8 glyph."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, img):
        if torch.rand(()) > self.p:
            return img
        f = img.float()[None]
        f = torch.nn.functional.max_pool2d(f, 3, 1, 1) if torch.rand(()) < 0.5 else -torch.nn.functional.max_pool2d(-f, 3, 1, 1)
        return f[0].to(img.dtype)


def make_transform(kind, size, mean, std, train):
    """Glyph augmentation. No flips: a mirrored letter is another letter (or none)."""
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    resize = [T.Resize(size, antialias=True)]
    if not train or kind == "none":
        return T.Compose(resize + norm)
    affine = T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.85, 1.1), shear=8)
    if kind == "affine":
        return T.Compose(resize + [affine] + norm)
    if kind == "strong":
        return T.Compose(resize + [affine, T.RandomApply([T.ElasticTransform(alpha=30.0, sigma=4.0)], p=0.5),
                                   RandomThickness(0.5)] + norm + [T.RandomErasing(p=0.2, scale=(0.02, 0.06), value=0)])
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


def loader(x, y, tf, batch, shuffle, workers=0, device="cpu", seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ArrayDataset(x, y, tf), batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=device == "cuda", drop_last=shuffle and len(y) > batch, generator=g,
                      persistent_workers=workers > 0)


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
def predict(net, x, size, batch=64, device="cpu", workers=0, tta=False):
    """Class probabilities (N, C) for uint8 images (N, H, W, 3)."""
    net.eval().to(device)
    tf = make_transform("none", size, net.mean, net.std, train=False)
    out = []
    for xb, _ in loader(x, np.zeros(len(x), int), tf, batch, False, workers, device):
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = net(xb).float()
            if tta:
                logits = (logits + net(torch.flip(xb, dims=[3])).float()) / 2
        out.append(torch.softmax(logits, 1).cpu())
    return torch.cat(out).numpy()


def train(cfg: TrainConfig, data, n_classes, device="cpu", workers=0, weights_dir=None, log=print):
    """data: {"train": (x, y), "val": (x, y)}. Returns (net with the best-val weights, history)."""
    seed_everything(cfg.seed)
    net = set_strategy(Net(cfg.backbone, n_classes, True, cfg.drop, weights_dir), cfg.strategy).to(device)
    tr_tf = make_transform(cfg.augment, cfg.input_size, net.mean, net.std, train=True)
    xtr, ytr = data["train"]
    dl = loader(xtr, ytr, tr_tf, cfg.batch_size, True, workers, device, cfg.seed)
    opt = make_optimizer(cfg, net)
    base = [g["lr"] for g in opt.param_groups]
    total = cfg.epochs * len(dl)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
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
        vl = float(-np.mean(np.log(np.clip(p[np.arange(len(yva)), yva], 1e-12, 1))))
        hist.append({"epoch": ep + 1, "train_loss": tl / max(n, 1), "val_acc": va, "val_loss": vl,
                     "lr": base[0] * lr_factor(cfg, max(step - 1, 0), total)})
        log(f"  epoch {ep + 1}/{cfg.epochs}: train loss {tl / max(n, 1):.3f}  val acc {va:.3f}  val loss {vl:.3f}")
        if va > best:
            best = va
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist, {"diverged": False, "seconds": time.perf_counter() - t0,
                       "best_epoch": int(np.argmax([h["val_acc"] for h in hist])) + 1}


def lr_range_test(cfg: TrainConfig, data, n_classes, device="cpu", workers=0, weights_dir=None,
                  start=1e-6, end=1.0, iters=100):
    """Smith's LR range test: raise the LR exponentially for `iters` steps, record the smoothed
    loss, stop when it explodes. Suggestion: the LR of the steepest descent of the loss."""
    seed_everything(cfg.seed)
    net = set_strategy(Net(cfg.backbone, n_classes, True, cfg.drop, weights_dir), cfg.strategy).to(device)
    tf = make_transform(cfg.augment, cfg.input_size, net.mean, net.std, train=True)
    xtr, ytr = data["train"]
    dl = loader(xtr, ytr, tf, cfg.batch_size, True, workers, device, cfg.seed)
    opt = make_optimizer(cfg, net)
    scales = [g.get("lr_scale", 1.0) for g in opt.param_groups]
    loss_fn = nn.CrossEntropyLoss()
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
