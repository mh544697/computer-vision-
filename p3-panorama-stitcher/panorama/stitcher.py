"""End-to-end stitcher: features -> registration -> inverse warping -> gains -> blend -> crop."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .blend import BLENDERS, Warped, apply_gains, gain_compensation
from .crop import largest_valid_rect
from .features import detect
from .geometry import apply, from_cylinder, to_cylinder
from .registration import Registration, register


@dataclass
class StitchResult:
    panorama: np.ndarray
    mask: np.ndarray
    registration: Registration
    warped: list
    canvas_size: tuple
    gains: np.ndarray | None
    crop_box: tuple | None
    n_features: list
    timings: dict = field(default_factory=dict)
    features: list = field(default_factory=list)     # the keypoints the registration used (pair.idx points into these)
    work_images: list = field(default_factory=list)  # the photos at working size (feature coordinates refer to these)


def _border(w, h, n=64):
    t = np.linspace(0, 1, n)
    return np.concatenate([np.c_[t * (w - 1), np.zeros(n)], np.c_[np.full(n, w - 1), t * (h - 1)],
                           np.c_[t[::-1] * (w - 1), np.full(n, h - 1)], np.c_[np.zeros(n), t[::-1] * (h - 1)]])


def to_panorama(reg: Registration, k, pts, size):
    """Image k pixel coordinates -> panorama coordinates (before the canvas shift)."""
    if reg.projection != "plane":
        pts = to_cylinder(pts, reg.focal, np.array(size, float) / 2)
    return apply(reg.transforms[k], pts)


def inverse_warp(img, reg: Registration, k, box, offset):
    """Inverse warping: for every canvas pixel in `box`, find where it comes from
    in the source photo, then sample it there (bilinear). Unlike forward warping
    this leaves no holes."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float64) + offset[0],
                         np.arange(y0, y1, dtype=np.float64) + offset[1])
    q = apply(np.linalg.inv(reg.transforms[k]), np.c_[xs.ravel(), ys.ravel()])
    if reg.projection != "plane":
        mx, my, valid = from_cylinder(q[:, 0], q[:, 1], reg.focal, (w / 2, h / 2))
    else:
        mx, my, valid = q[:, 0], q[:, 1], np.ones(len(q), bool)
    shape = (y1 - y0, x1 - x0)
    mx = mx.reshape(shape).astype(np.float32)
    my = my.reshape(shape).astype(np.float32)
    inside = valid.reshape(shape) & (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = cv2.erode(inside.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return out, mask


class Stitcher:
    def __init__(self, features="sift", blend="multiband", projection="auto", crop=True, gain=True,
                 refine=True, max_side=2000, max_canvas_mp=80, focal_guess=None, log=print):
        """focal_guess: rough focal length in pixels of the *input* photos (e.g. from
        EXIF). Only used to pre-warp images for feature detection; the final focal
        length is estimated from the homographies. Default 0.8 x the longer side."""
        self.focal_guess = focal_guess
        self.features, self.blend, self.projection = features, blend, projection
        self.crop, self.gain, self.refine = crop, gain, refine
        self.max_side, self.max_canvas_mp, self.log = max_side, max_canvas_mp, log

    def stitch(self, images) -> StitchResult:
        t = {}
        t0 = time.perf_counter()
        imgs = []
        for im in images:
            s = min(1.0, self.max_side / max(im.shape[:2])) if self.max_side else 1.0
            imgs.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im)
        cyl = None
        if self.projection != "plane":
            s0 = min(1.0, self.max_side / max(images[0].shape[:2])) if self.max_side else 1.0
            cyl = (self.focal_guess * s0) if self.focal_guess else 0.8 * max(imgs[0].shape[:2])
        feats = [detect(im, self.features, cylinder_f=cyl) for im in imgs]
        t["features"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        reg = register(feats, self.projection, refine_global=self.refine)
        t["registration"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        boxes = {}
        for k in reg.order:
            h, w = imgs[k].shape[:2]
            q = to_panorama(reg, k, _border(w, h), (w, h))
            boxes[k] = (q.min(axis=0), q.max(axis=0))
        lo = np.min([b[0] for b in boxes.values()], axis=0)
        hi = np.max([b[1] for b in boxes.values()], axis=0)
        W, H = int(np.ceil(hi[0] - lo[0])) + 1, int(np.ceil(hi[1] - lo[1])) + 1
        if W * H > self.max_canvas_mp * 1e6:
            raise RuntimeError(f"canvas would be {W}x{H}; try --projection cylindrical or a smaller --max-side")
        warped = []
        for k in reg.order:
            b0, b1 = boxes[k]
            box = (int(np.floor(b0[0] - lo[0])), int(np.floor(b0[1] - lo[1])),
                   min(W, int(np.ceil(b1[0] - lo[0])) + 1), min(H, int(np.ceil(b1[1] - lo[1])) + 1))
            img_w, mask = inverse_warp(imgs[k], reg, k, box, lo)
            warped.append(Warped(box[0], box[1], img_w, mask))
        t["warping"] = time.perf_counter() - t0

        gains = None
        if self.gain and len(warped) > 1:
            gains = gain_compensation(warped)
            apply_gains(warped, gains)
        t0 = time.perf_counter()
        pano = BLENDERS[self.blend](warped, (W, H))
        mask = np.zeros((H, W), np.uint8)
        for wp in warped:
            x0, y0, x1, y1 = wp.box
            mask[y0:y1, x0:x1] |= wp.mask
        t["blending"] = time.perf_counter() - t0

        crop_box = None
        if self.crop:
            x0, y0, x1, y1 = largest_valid_rect(mask)
            if (x1 - x0) * (y1 - y0) > 0.3 * W * H:
                crop_box = (x0, y0, x1, y1)
                pano, mask = pano[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        return StitchResult(pano, mask, reg, warped, (W, H), gains, crop_box, [len(f.pts) for f in feats], t, feats, imgs)


def draw_matches(img1, img2, f1, f2, pair, max_lines=150):
    """Side-by-side inlier matches for one pair (debug/report figure)."""
    h = max(img1.shape[0], img2.shape[0])
    canvas = np.zeros((h, img1.shape[1] + img2.shape[1], 3), np.uint8)
    canvas[:img1.shape[0], :img1.shape[1]] = img1
    canvas[:img2.shape[0], img1.shape[1]:] = img2
    sel = pair.idx[pair.inliers] if pair.inliers is not None else pair.idx[:0]
    out = pair.idx[~pair.inliers] if pair.inliers is not None else pair.idx
    rng = np.random.default_rng(0)
    for (a, b) in out[rng.permutation(len(out))[:max_lines // 3]]:
        p, q = f1.pts[a], f2.pts[b] + [img1.shape[1], 0]
        cv2.line(canvas, tuple(p.astype(int)), tuple(q.astype(int)), (0, 0, 200), 1, cv2.LINE_AA)
    for (a, b) in sel[rng.permutation(len(sel))[:max_lines]]:
        p, q = f1.pts[a], f2.pts[b] + [img1.shape[1], 0]
        cv2.line(canvas, tuple(p.astype(int)), tuple(q.astype(int)), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(p.astype(int)), 3, (0, 255, 255), -1)
        cv2.circle(canvas, tuple(q.astype(int)), 3, (0, 255, 255), -1)
    return canvas
