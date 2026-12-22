"""Size of one fruit from its outline: naive back-projection vs. an ellipsoid fit.

naive:  map the outline from the image onto the table plane (homography) and fit an
        ellipse. Correct for a flat object; for a round one it measures the *shadow* the
        fruit would cast from the camera, which is larger than the fruit, more so the
        taller the fruit and the more tilted the phone.
fit:    model the fruit as an ellipsoid resting on the table (semi-axes a, b and height
        c = hratio * b, turned by yaw) and adjust x, y, yaw, a, b until its projected
        outline (geometry.outline_conic) matches the photographed one. Outline points
        shared with a touching neighbour or the frame edge are left out.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import ellipsoid_quadric, outline_conic, sampson

HRATIO = {"tomato": 0.83, "date": 0.92}          # height / width, measured once per kind


def outline_points(labels, k, max_pts=240):
    """Outline of fruit k (pixels) and a flag per point: True = a real fruit/table edge
    (not a cut against a neighbour or the frame)."""
    m = (labels == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    h, w = labels.shape
    # traced boundaries run through the centres of the edge pixels: move them half a pixel out
    tang = np.roll(c, -2, axis=0) - np.roll(c, 2, axis=0)
    nrm = np.c_[tang[:, 1], -tang[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    probe = np.round(c + 1.5 * nrm).astype(int)
    probe[:, 0] = probe[:, 0].clip(0, w - 1)
    probe[:, 1] = probe[:, 1].clip(0, h - 1)
    nrm[m[probe[:, 1], probe[:, 0]] > 0] *= -1             # make it point out of the fruit
    ci = c.astype(int)
    c = c + 0.5 * nrm
    others = ((labels > 0) & (labels != k)).astype(np.uint8)
    near = cv2.dilate(others, np.ones((7, 7), np.uint8))
    real = (near[ci[:, 1], ci[:, 0]] == 0) & (ci[:, 0] > 2) & (ci[:, 1] > 2) & (ci[:, 0] < w - 3) & (ci[:, 1] < h - 3)
    step = max(1, len(c) // max_pts)
    return c[::step], real[::step]


def naive_size(ideal_pts, H_plane):
    """(length, width, centre xy, angle deg) in mm from outline points (ideal pixels)."""
    pts = cv2.perspectiveTransform(ideal_pts.reshape(-1, 1, 2), np.linalg.inv(H_plane)).reshape(-1, 2)
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(pts.astype(np.float32))
    if d1 >= d2:
        return d1, d2, np.array([cx, cy]), ang
    return d2, d1, np.array([cx, cy]), ang + 90


def height_corrected_centre(naive_xy, cam_centre, height):
    """The naive centre is where the ray through the fruit's centre (at `height` above the
    table) meets the table, i.e. pushed away from the camera's foot point. Undo that."""
    F, h = np.asarray(cam_centre[:2], float), float(cam_centre[2])
    return (np.asarray(naive_xy, float) * (h - height) + F * height) / h


def fit_ellipsoid(ideal_pts, P, init_xy, init_len, init_wid, init_yaw_deg, hratio):
    """Least-squares fit of (x, y, yaw, a, b); returns dict with a, b, c, x, y, yaw, rms (px).
    init_*: the naive estimate (its size is an upper bound: the fruit cannot be bigger)."""
    def unpack(p):
        x, y, yaw, la, lb = p
        a, b = np.exp(la), np.exp(lb)
        return x, y, yaw, a, b, hratio * min(a, b)

    def resid(p):
        x, y, yaw, a, b, c = unpack(p)
        try:
            C = outline_conic(P, ellipsoid_quadric(x, y, a, b, c, yaw))
        except np.linalg.LinAlgError:
            return np.full(len(ideal_pts), 1e3)
        return sampson(C, ideal_pts)

    p0 = np.array([init_xy[0], init_xy[1], np.radians(init_yaw_deg), np.log(max(init_len, 2) / 2 * 0.95),
                   np.log(max(init_wid, 2) / 2 * 0.95)])
    span = max(init_len, init_wid)
    lo = np.array([p0[0] - span, p0[1] - span, -np.inf, np.log(1.0), np.log(1.0)])
    hi = np.array([p0[0] + span, p0[1] + span, np.inf, np.log(span * 0.6), np.log(span * 0.6)])
    best = None
    for dyaw in (0.0, np.pi / 2):                   # the long axis may be either way at the start
        q0 = p0.copy()
        q0[2] += dyaw
        if dyaw:
            q0[3], q0[4] = p0[4], p0[3]
        q0 = np.clip(q0, lo + 1e-6, hi - 1e-6)
        r = least_squares(resid, q0, bounds=(lo, hi), loss="soft_l1", f_scale=1.5, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    x, y, yaw, a, b, c = unpack(best.x)
    rms = float(np.sqrt(np.mean(resid(best.x) ** 2)))
    if b > a:
        a, b, yaw = b, a, yaw + np.pi / 2
    return {"x": x, "y": y, "yaw": yaw, "a": a, "b": b, "c": c, "rms": rms}
