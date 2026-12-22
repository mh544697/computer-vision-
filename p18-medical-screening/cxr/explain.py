"""Where the network looks: occlusion sensitivity (the brief's Week 12 method) and Grad-CAM.

Occlusion (Zeiler & Fergus 2014): slide a grey square over the image and record how much the
pneumonia probability drops. Model-agnostic and easy to explain; one forward pass per position.
Grad-CAM (Selvaraju et al. 2017): the last convolutional feature maps weighted by the gradient
of the pneumonia logit; one backward pass, coarser (the feature map is 7 x 7 at 224 px).
Both should light up the lungs. If they light up the side marker, the border or the shoulders,
the model is using a shortcut, as reported for chest X-ray models (Zech et al. 2018).
"""
from __future__ import annotations

import numpy as np
import torch

from .engine import make_transform


def _tensor(net, img, size):
    tf = make_transform("none", size, net.mean, net.std, train=False)
    a = np.array(img)                                     # a copy: cached images are read-only
    t = torch.from_numpy(a)[None].expand(3, -1, -1).contiguous() if a.ndim == 2 else torch.from_numpy(a).permute(2, 0, 1)
    dev = next((q.device for q in net.parameters()), torch.device("cpu"))
    return tf(t)[None].to(dev)


@torch.no_grad()
def occlusion(net, img, size=224, patch=None, stride=None, batch=64, target=1):
    """Map (size x size) of the drop in P(target) when that region is greyed out."""
    net.eval()
    x = _tensor(net, img, size)
    patch = patch or size // 7
    stride = stride or patch // 2
    base = torch.softmax(net(x), 1)[0, target].item()
    pos = [(i, j) for i in range(0, size - patch + 1, stride) for j in range(0, size - patch + 1, stride)]
    heat = np.zeros((size, size), np.float32)
    count = np.zeros((size, size), np.float32)
    for k in range(0, len(pos), batch):
        chunk = pos[k:k + batch]
        xb = x.repeat(len(chunk), 1, 1, 1)
        for n, (i, j) in enumerate(chunk):
            xb[n, :, i:i + patch, j:j + patch] = 0.0                      # 0 = the dataset mean after normalisation
        p = torch.softmax(net(xb), 1)[:, target].cpu().numpy()
        for n, (i, j) in enumerate(chunk):
            heat[i:i + patch, j:j + patch] += base - p[n]
            count[i:i + patch, j:j + patch] += 1
    return heat / np.maximum(count, 1), base


def gradcam(net, img, size=224, target=1):
    """Grad-CAM map (size x size, 0..1) for the target class."""
    net.eval()
    x = _tensor(net, img, size).requires_grad_(False)
    bb = net.backbone
    feats = bb.forward_features(x)
    if feats.ndim != 4:                                   # transformers: no spatial map in this form
        return None
    feats.retain_grad()
    logit = net.head(bb.forward_head(feats, pre_logits=True))[0, target]
    net.zero_grad()
    logit.backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach()
    cam = torch.nn.functional.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def border_share(heat, frac=0.12):
    """Share of the positive evidence that lies in the outer `frac` border of the image (shortcut check)."""
    h = np.clip(heat, 0, None)
    n = heat.shape[0]
    b = max(1, int(frac * n))
    inner = h[b:n - b, b:n - b].sum()
    return float(1 - inner / max(h.sum(), 1e-12))
