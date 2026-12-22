"""Marker pose, its two-fold ambiguity, and smoothing over time.

1. solvePnP on the 4 corners (IPPE: Collins & Bartoli's planar solver) returns *two* poses.
   A small or distant square looks almost the same tilted one way or the other, so the two
   have similar reprojection errors and frame-to-frame noise makes the best-fitting one
   alternate between them: the overlay visibly flips. Fix: follow both as hypotheses and show
   the one with the lower recent (decayed) reprojection error (see Tracker).
2. Optional One-Euro filter (Casiez et al. 2012) on translation and rotation (quaternion):
   heavy smoothing when the marker is still, little when it moves fast. Off by default: with
   sub-pixel corners and a calibrated camera the per-frame pose is already steady (~1 px at
   the card), and a hand-held camera never stops moving, so a low-pass filter's lag costs
   more than the noise it removes. LIGHT is the measured best setting; it helps for small,
   distant markers and noisier corners (see the README).
3. Short dropouts (motion blur, a hand passing) keep the last pose for a few frames, fading.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


LIGHT = dict(min_cutoff=3.0, beta=0.3, beta_rot=30.0)       # --smooth
TEXTBOOK = dict(min_cutoff=1.0, beta=0.02, beta_rot=2.0)     # a common default, for comparison


def solve(det, cam, method="ippe"):
    """[(rvec, tvec, reprojection error px)] best first (1 or 2 solutions)."""
    flag = cv2.SOLVEPNP_IPPE_SQUARE if (method == "ippe" and _is_square(det.object_pts)) else cv2.SOLVEPNP_IPPE
    if method == "iterative":
        ok, r, t = cv2.solvePnP(det.object_pts, det.corners, cam.K, cam.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        return [(r.ravel(), t.ravel(), _err(det, cam, r, t))] if ok else []
    n, rs, ts, errs = cv2.solvePnPGeneric(det.object_pts, det.corners, cam.K, cam.dist, flags=flag)
    sols = [(rs[i].ravel(), ts[i].ravel(), float(np.ravel(errs)[i]) if errs is not None else _err(det, cam, rs[i], ts[i]))
            for i in range(n)]
    sols = [s for s in sols if s[1][2] > 0]          # marker in front of the camera
    return sorted(sols, key=lambda s: s[2])


def _is_square(obj):
    d = np.linalg.norm(obj - np.roll(obj, -1, axis=0), axis=1)
    return np.allclose(d, d[0], rtol=1e-6)


def _err(det, cam, r, t):
    p, _ = cv2.projectPoints(det.object_pts, r, t, cam.K, cam.dist)
    return float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - det.corners) ** 2, axis=1))))


def quat(rvec):
    R = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def quat_to_rvec(q):
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return cv2.Rodrigues(R)[0].ravel()


def rot_dist_deg(r1, r2):
    q1, q2 = quat(r1), quat(r2)
    return float(np.degrees(2 * np.arccos(min(1.0, abs(np.dot(q1, q2))))))


class OneEuro:
    """One-Euro low-pass filter for a vector signal."""

    def __init__(self, fps, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.dt, self.mc, self.beta, self.dc = 1.0 / fps, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / self.dt)

    def __call__(self, x):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) / self.dt
        a_d = self._alpha(self.dc)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.mc + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(cutoff)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


@dataclass
class Track:
    rvec: np.ndarray             # the pose shown (filtered if smoothing is on)
    tvec: np.ndarray
    raw_rvec: np.ndarray         # this frame's chosen PnP solution
    raw_tvec: np.ndarray
    error_px: float
    age: int = 0                 # frames since the last detection (0 = seen now)
    switches: int = 0            # times the chosen branch changed
    branches: list | None = field(default=None, repr=False)     # [(rvec, tvec)] for the two IPPE hypotheses
    cost: np.ndarray | None = field(default=None, repr=False)   # their decayed sum of squared reprojection errors
    chosen: int = 0
    ft: OneEuro | None = field(default=None, repr=False)
    fq: OneEuro | None = field(default=None, repr=False)


class Tracker:
    """Per-marker pose tracks.

    Disambiguation: the two IPPE solutions are followed as two hypotheses ("branches"). Each
    frame the solutions are matched to the branches by rotation, each branch adds its squared
    reprojection error to a decaying sum, and the branch with the lower sum is shown. On average
    the true pose fits better, so the choice settles on it and no longer flips with the
    frame-to-frame noise; a clearly better fit still wins within a few frames.

    min_cutoff (Hz): smoothing when still (lower = steadier, more lag). beta: how fast the cutoff
    rises with speed, separately for translation (per mm/s) and rotation (per unit-quaternion/s,
    ~ per rad/s / 2), because the two speeds live on very different scales.
    """

    def __init__(self, cam, fps=30.0, smooth=False, disambiguate=True, hold=6, min_cutoff=3.0, beta=0.3,
                 beta_rot=30.0, max_error_px=4.0, method="ippe", decay=0.9):
        self.cam, self.fps, self.smooth, self.disamb, self.hold = cam, fps, smooth, disambiguate, hold
        self.mc, self.beta, self.beta_r, self.max_err, self.method = min_cutoff, beta, beta_rot, max_error_px, method
        self.decay = decay
        self.tracks: dict[str, Track] = {}

    def _choose(self, tr, sols):
        """(index into the branches, new branches, new costs)."""
        if tr is None or tr.branches is None:
            br = [(s[0], s[1]) for s in sols]
            cost = np.array([s[2] ** 2 for s in sols] + [np.inf] * (2 - len(sols)))
            br += [br[0]] * (2 - len(br))
            return int(np.argmin(cost)), br, cost
        b = tr.branches
        cost = tr.cost * self.decay
        new = list(b)
        if len(sols) == 2:
            same = rot_dist_deg(sols[0][0], b[0][0]) + rot_dist_deg(sols[1][0], b[1][0])
            swap = rot_dist_deg(sols[0][0], b[1][0]) + rot_dist_deg(sols[1][0], b[0][0])
            order = (0, 1) if same <= swap else (1, 0)
            for k in range(2):
                new[k] = (sols[order[k]][0], sols[order[k]][1])
                cost[k] += sols[order[k]][2] ** 2
        else:                                   # unambiguous frame: the other branch gets a full penalty
            k = int(np.argmin([rot_dist_deg(sols[0][0], b[j][0]) for j in range(2)]))
            new[k] = (sols[0][0], sols[0][1])
            cost[k] += sols[0][2] ** 2
            cost[1 - k] += self.max_err ** 2
        cost = np.where(np.isfinite(cost), cost, 1e6)
        return int(np.argmin(cost)), new, cost

    def update(self, detections):
        seen = set()
        for d in detections:
            sols = solve(d, self.cam, self.method)
            if not sols or sols[0][2] > self.max_err:
                continue
            tr = self.tracks.get(d.key)
            if self.disamb and self.method != "iterative":
                k, branches, cost = self._choose(tr, sols)
                r, t = branches[k]
                e = next((s[2] for s in sols if s[0] is r), sols[0][2])
            else:
                (r, t, e), k, branches, cost = sols[0], 0, None, None
            if tr is None:
                tr = Track(r, t, r, t, e)
                if self.smooth:
                    tr.ft, tr.fq = OneEuro(self.fps, self.mc, self.beta), OneEuro(self.fps, self.mc, self.beta_r)
                    tr.ft(t)
                    tr.fq(quat(r))
                self.tracks[d.key] = tr
            else:
                tr.switches += int(k != tr.chosen)
                if self.smooth:
                    q = quat(r)
                    if np.dot(q, tr.fq.x) < 0:          # same rotation, other sign: keep continuity
                        q = -q
                    tr.tvec, tr.rvec = tr.ft(t), quat_to_rvec(tr.fq(q))
                else:
                    tr.rvec, tr.tvec = r, t
                tr.raw_rvec, tr.raw_tvec, tr.error_px, tr.age = r, t, e, 0
            tr.branches, tr.cost, tr.chosen = branches, cost, k
            seen.add(d.key)
        for k in list(self.tracks):
            if k not in seen:
                self.tracks[k].age += 1
                if self.tracks[k].age > self.hold:
                    del self.tracks[k]
        return self.tracks
