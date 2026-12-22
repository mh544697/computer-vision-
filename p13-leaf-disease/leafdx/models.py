"""Pretrained backbones (timm) + a new classification head, and how much of the backbone trains.

Transfer strategies:
  frozen   backbone fixed (BatchNorm statistics too), only the new head learns   (the brief's Week 12 recipe)
  partial  the top third of the backbone's stages also learns
  full     everything learns; the backbone at a lower LR than the head (discriminative LR),
           optionally with layer-wise decay (each earlier stage x layer_decay)

Weights: on Colab/Kaggle timm downloads them from the Hugging Face hub (the tags below). Offline,
put <name>.safetensors in a folder and pass weights_dir (or set LEAFDX_WEIGHTS); the local runs in
the README used the same ImageNet weights, from the timm GitHub releases.
"""
from __future__ import annotations

import os
from pathlib import Path

import timm
import torch
from timm.models import group_parameters
from torch import nn

HF_TAGS = {
    "mobilenetv3_large_100": "mobilenetv3_large_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "resnet18d": "resnet18d.ra2_in1k",
    "resnet50": "resnet50.ram_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "vit_small_patch16_224": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "efficientnet_b2": "efficientnet_b2.ra_in1k",
    "densenet121": "densenet121.ra_in1k",
}


def backbone(name, pretrained=True, weights_dir=None):
    if os.environ.get("LEAFDX_PRETRAINED") == "0":          # tests: random weights, no download
        pretrained = False
    wd = weights_dir or os.environ.get("LEAFDX_WEIGHTS")
    local = Path(wd) / f"{name}.safetensors" if wd else None
    if pretrained and local is not None and local.exists():
        from safetensors.torch import load_file
        m = timm.create_model(name, pretrained=False)
        m.load_state_dict(load_file(str(local)))
    else:
        m = timm.create_model(HF_TAGS.get(name, name), pretrained=pretrained)
    m.reset_classifier(0)
    return m


@torch.no_grad()
def feature_dim(bb):
    """Size of the pooled output (num_features is the pre-head width for MobileNetV3: 960 vs 1280)."""
    was = bb.training
    bb.eval()
    d = int(bb(torch.zeros(1, 3, 64, 64)).shape[1])
    bb.train(was)
    return d


class Net(nn.Module):
    def __init__(self, name, n_classes, pretrained=True, drop=0.2, weights_dir=None):
        super().__init__()
        self.name = name
        self.backbone = backbone(name, pretrained, weights_dir)
        self.feature_dim = feature_dim(self.backbone)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.feature_dim, n_classes))
        cfg = self.backbone.pretrained_cfg
        self.mean, self.std = tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))
        self.strategy = "full"

    def forward(self, x):
        return self.head(self.backbone(x))

    def train(self, mode=True):
        """Modules with nothing to learn stay in eval mode: frozen BatchNorm keeps its ImageNet statistics."""
        super().train(mode)
        if mode:
            for m in self.backbone.modules():
                own = list(m.parameters(recurse=False))
                if own and not any(p.requires_grad for p in own):
                    m.eval()
        return self


def stage_groups(bb):
    """[[param names]] from the stem to the last stage (timm's coarse grouping)."""
    g = group_parameters(bb, bb.group_matcher(coarse=True))
    return [g[k] for k in sorted(g)]


def set_strategy(net, strategy):
    names = dict(net.backbone.named_parameters())
    for p in names.values():
        p.requires_grad = strategy == "full"
    if strategy == "partial":
        groups = stage_groups(net.backbone)
        top = groups[-max(1, -(-len(groups) // 3)):]                  # the top third of the stages
        for grp in top:
            for n in grp:
                names[n].requires_grad = True
    elif strategy not in ("frozen", "full"):
        raise ValueError(f"unknown strategy {strategy}")
    for p in net.head.parameters():
        p.requires_grad = True
    net.strategy = strategy
    return net


def param_groups(net, lr, weight_decay=1e-4, backbone_lr_mult=0.1, layer_decay=None):
    """Optimizer groups: the head at lr, the trainable backbone at lr * backbone_lr_mult
    (each earlier stage x layer_decay more if given). No weight decay on biases and norms."""
    groups = []

    def add(params, scale):
        decay = [p for p in params if p.requires_grad and p.ndim > 1]
        no_decay = [p for p in params if p.requires_grad and p.ndim <= 1]
        if decay:
            groups.append({"params": decay, "lr": lr * scale, "weight_decay": weight_decay, "lr_scale": scale})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr * scale, "weight_decay": 0.0, "lr_scale": scale})

    add(list(net.head.parameters()), 1.0)
    names = dict(net.backbone.named_parameters())
    stages = stage_groups(net.backbone)
    for i, grp in enumerate(stages):
        depth_from_top = len(stages) - 1 - i
        scale = backbone_lr_mult * (layer_decay ** depth_from_top if layer_decay else 1.0)
        add([names[n] for n in grp], scale)
    return groups


def count_params(net, trainable_only=False):
    return sum(p.numel() for p in net.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def cpu_latency_ms(net, size=224, reps=5):
    """Batch-1 CPU inference time (a phone-ish deployment number)."""
    import time
    net = net.eval().cpu()
    x = torch.randn(1, 3, size, size)
    net(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        net(x)
    return 1000 * (time.perf_counter() - t0) / reps
