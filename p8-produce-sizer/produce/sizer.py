"""Photo in, measured fruit out: the whole pipeline in one call."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .reference import locate
from .geometry import Camera, camera_centre, conic_points, ellipsoid_quadric, outline_conic, plane_homography, projection
from .measure import HRATIO, fit_ellipsoid, height_corrected_centre, naive_size, outline_points
from .ripeness import card_gains, colour_features
from .segment import foreground, grabcut_refine, split

# size classes: upper bounds (mm) of each class, measured on the largest horizontal dimension
GRADES = {"tomato": [(47, "below 47"), (57, "47-57"), (67, "57-67"), (82, "67-82"), (102, "82-102"), (1e9, "102+")],
          "date": [(30, "S <30"), (40, "M 30-40"), (50, "L 40-50"), (1e9, "XL 50+")]}
DENSITY = {"tomato": 0.95, "date": 1.25}               # g / cm^3, for the weight estimate


def _fit_rms(labels, k, cam, P, Hp, Cc, hr):
    pts, real = outline_points(labels, k)
    if pts is None or len(pts) < 12:
        return None
    ip = cam.undistort_points(pts)
    use = ip[real] if real.sum() >= max(12, 0.35 * len(real)) else ip
    L, Wd, ctr, ang = naive_size(use, Hp)
    return fit_ellipsoid(use, P, height_corrected_centre(ctr, Cc, hr * Wd / 2 * 0.9), L, Wd, ang, hr)["rms"]


def _resplit_bad_fits(labels, cam, P, Hp, Cc, hr, min_area, side, bad_px=3.0):
    """A region whose outline is far from any ellipsoid is often two fruit that touch and
    looked convex together (one partly behind the other in a tilted view). Force a split of
    that region; keep it only if the pieces fit clearly better."""
    out = labels.copy()
    nxt = labels.max() + 1
    for k in range(1, labels.max() + 1):
        m = labels == k
        if m.sum() < 2 * min_area:
            continue
        rms = _fit_rms(labels, k, cam, P, Hp, Cc, hr)
        if rms is None or rms < bad_px:
            continue
        parts = split(m.astype(np.uint8) * 255, min_sep_px=max(4, int(4 * side)), solidity=1.01, h_frac=0.12)
        ids = [j for j in range(1, parts.max() + 1) if (parts == j).sum() >= min_area]
        if len(ids) < 2:
            continue
        trial = labels.copy()
        trial[m] = 0
        new = []
        for j in ids:
            trial[parts == j] = nxt + len(new)
            new.append(nxt + len(new))
        rr = [_fit_rms(trial, j, cam, P, Hp, Cc, hr) for j in new]
        if all(r is not None for r in rr) and np.mean(rr) < 0.6 * rms:
            out[m] = 0
            for j, lab in zip(ids, new):
                out[parts == j] = lab
            nxt += len(new)
    return out


def grade(kind, length_mm):
    for ub, name in GRADES[kind]:
        if length_mm < ub:
            return name
    return GRADES[kind][-1][1]


@dataclass
class Fruit:
    label: int
    length_mm: float
    width_mm: float
    height_mm: float
    naive_length_mm: float
    naive_width_mm: float
    grade: str
    stage: str | None
    stage_margin: float | None
    volume_cm3: float
    weight_g: float
    centroid: tuple
    fit_rms_px: float
    cut_by_frame: bool
    flags: list = field(default_factory=list)
    outline_px: np.ndarray | None = None
    fitted_px: np.ndarray | None = None


@dataclass
class Result:
    fruits: list
    card: np.ndarray | None
    card_error_px: float | None
    labels: np.ndarray
    warnings: list


def measure_photo(img, cam: Camera, kind, ripeness=None, use_grabcut=True, use_fit=True, hratio=None,
                  reference="card", marker_mm=40.0, white_balance=True):
    if img is None or img.ndim != 3:
        raise RuntimeError("not a colour photo")
    warnings = []
    q, rvec, tvec, err, excl, white, side_mm = locate(img, cam, reference, marker_mm)
    if err > 2.5:
        warnings.append(f"card corners fit the card shape only to {err:.1f} px: is the card bent or partly hidden?")
    P = projection(cam.K, rvec, tvec)
    Hp = plane_homography(cam.K, rvec, tvec)
    Cc = camera_centre(rvec, tvec)
    # pixels per mm near the reference, to set sizes in pixels
    side = np.linalg.norm(q[1] - q[0]) / side_mm
    min_area = int((12 * side) ** 2)
    fg, _ = foreground(img, excl, min_area=min_area)
    labels = split(fg, min_sep_px=max(6, int(6 * side)))
    if use_grabcut:
        labels = grabcut_refine(img, labels, ring=max(6, int(2.5 * side)))
    gains = card_gains(img, white[0], white[1]) if white_balance else np.ones(3)
    hr = hratio or HRATIO[kind]
    if use_fit:
        labels = _resplit_bad_fits(labels, cam, P, Hp, Cc, hr, min_area, side)
    fruits = []
    for k in range(1, labels.max() + 1):
        mask = labels == k
        if mask.sum() < min_area:
            continue
        pts, real = outline_points(labels, k)
        if pts is None or len(pts) < 12:
            continue
        ip = cam.undistort_points(pts)
        use = ip[real] if real.sum() >= max(12, 0.35 * len(real)) else ip
        L, Wd, ctr, ang = naive_size(use, Hp)
        flags = []
        h, w = img.shape[:2]
        cut = bool((pts[:, 0] < 3).any() or (pts[:, 1] < 3).any() or (pts[:, 0] > w - 4).any() or (pts[:, 1] > h - 4).any())
        if cut:
            flags.append("cut off by the frame edge")
        if real.mean() < 0.6:
            flags.append("mostly touching others: size less certain")
        fitted = None
        if use_fit:
            init = height_corrected_centre(ctr, Cc, hr * Wd / 2 * 0.9)
            f = fit_ellipsoid(use, P, init, L, Wd, ang, hr)
            length, width, height = 2 * f["a"], 2 * f["b"], 2 * f["c"]
            rms = f["rms"]
            if rms > 3.0:
                flags.append(f"outline does not look like an ellipsoid (fit {rms:.1f} px): misshapen or merged?")
            try:
                fitted = conic_points(outline_conic(P, ellipsoid_quadric(f["x"], f["y"], f["a"], f["b"], f["c"], f["yaw"])))
            except np.linalg.LinAlgError:
                fitted = None
            if fitted is not None:     # back into the distorted photo for drawing
                nrm = cv2.undistortPoints(fitted.reshape(-1, 1, 2), cam.K, np.zeros(5)).reshape(-1, 2)
                fitted, _ = cv2.projectPoints(np.c_[nrm, np.ones(len(nrm))].reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                              cam.K, cam.dist)
                fitted = fitted.reshape(-1, 2)
        else:
            length, width, height, rms = L, Wd, hr * Wd, 0.0
        vol = 4 / 3 * np.pi * (length / 2) * (width / 2) * (height / 2) / 1000
        stage, margin = (None, None)
        if ripeness is not None:
            stage, margin = ripeness.predict(kind, colour_features(img, mask, gains))
        ys, xs = np.nonzero(mask)
        fruits.append(Fruit(k, float(length), float(width), float(height), float(L), float(Wd), grade(kind, length),
                            stage, margin, float(vol), float(vol * DENSITY[kind]), (float(xs.mean()), float(ys.mean())),
                            float(rms), cut, flags, pts, fitted))
    return Result(fruits, q, err, labels, warnings)
