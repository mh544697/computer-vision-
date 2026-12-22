"""Court line templates in metres. Origin = court centre, x along the length,
y along the width. y grows toward the *near* touchline: the camera is assumed
to be on that side, so it appears at the bottom of the photo.

Futsal: FIFA Futsal Laws of the Game, Law 1 (penalty area = 6 m quarter circles
centred on the outside of each goalpost, joined by a 3.16 m line; centre circle
3 m; penalty marks at 6 m and 10 m). Default 40 x 20 m; campus courts vary, so
length and width are parameters.
Basketball: FIBA, 28 x 15 m (key 4.90 m wide to the free-throw line 5.80 m from
the baseline, three-point line 6.75 m from the point below the basket and 0.90 m
from the sidelines, circles 1.80 m).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Court:
    name: str
    length: float
    width: float
    segments: list = field(default_factory=list)   # (x1, y1, x2, y2)
    arcs: list = field(default_factory=list)       # (cx, cy, r, start_deg, end_deg)
    spots: list = field(default_factory=list)      # (x, y)
    keypoints: dict = field(default_factory=dict)  # name -> (x, y), for evaluation

    def x_lines(self):
        """Distinct x of segments parallel to the goal lines (constant x), with their y extent."""
        out = {}
        for x1, y1, x2, y2 in self.segments:
            if abs(x1 - x2) < 1e-9:
                out.setdefault(round(x1, 3), []).append((min(y1, y2), max(y1, y2)))
        return sorted(out.items())

    def y_lines(self):
        out = {}
        for x1, y1, x2, y2 in self.segments:
            if abs(y1 - y2) < 1e-9:
                out.setdefault(round(y1, 3), []).append((min(x1, x2), max(x1, x2)))
        return sorted(out.items())

    def sample(self, step=0.1):
        """Points every `step` metres along every line and arc (for scoring a homography)."""
        pts = []
        for x1, y1, x2, y2 in self.segments:
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
            t = np.linspace(0, 1, n)
            pts.append(np.c_[x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
        for cx, cy, r, a0, a1 in self.arcs:
            n = max(4, int(np.radians(abs(a1 - a0)) * r / step))
            a = np.radians(np.linspace(a0, a1, n))
            pts.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
        return np.concatenate(pts)


def futsal(length=40.0, width=20.0) -> Court:
    L, W = length / 2, width / 2
    c = Court("futsal", length, width)
    c.segments += [(-L, -W, L, -W), (-L, W, L, W), (-L, -W, -L, W), (L, -W, L, W), (0, -W, 0, W)]
    c.arcs.append((0, 0, 3.0, 0, 360))
    post = 1.58  # outside of a goalpost: 3 m goal + 8 cm post
    for s in (-1, 1):
        gx = s * L
        c.segments.append((gx - s * 6.0, -post, gx - s * 6.0, post))  # the 3.16 m line
        # quarter circles from the goal line to the 3.16 m line
        if s < 0:
            c.arcs += [(gx, -post, 6.0, 270, 360), (gx, post, 6.0, 0, 90)]
        else:
            c.arcs += [(gx, -post, 6.0, 180, 270), (gx, post, 6.0, 90, 180)]
        c.spots += [(gx - s * 6.0, 0), (gx - s * 10.0, 0)]
    c.spots.append((0, 0))
    c.keypoints = {"corner_far_left": (-L, -W), "corner_far_right": (L, -W), "corner_near_right": (L, W),
                   "corner_near_left": (-L, W), "halfway_far": (0, -W), "halfway_near": (0, W), "centre": (0, 0),
                   "penalty_left": (-L + 6, 0), "penalty_right": (L - 6, 0),
                   "second_penalty_left": (-L + 10, 0), "second_penalty_right": (L - 10, 0)}
    return c


def basketball(length=28.0, width=15.0) -> Court:
    L, W = length / 2, width / 2
    c = Court("basketball", length, width)
    c.segments += [(-L, -W, L, -W), (-L, W, L, W), (-L, -W, -L, W), (L, -W, L, W), (0, -W, 0, W)]
    c.arcs.append((0, 0, 1.8, 0, 360))
    key_w, ft = 2.45, 5.80
    corner_y = W - 0.90
    for s in (-1, 1):
        bx = s * L
        basket = bx - s * 1.575
        ftx = bx - s * ft
        c.segments += [(bx, -key_w, ftx, -key_w), (bx, key_w, ftx, key_w), (ftx, -key_w, ftx, key_w)]
        dx = np.sqrt(6.75 ** 2 - corner_y ** 2)
        c.segments += [(bx, -corner_y, basket - s * dx, -corner_y), (bx, corner_y, basket - s * dx, corner_y)]
        a = np.degrees(np.arcsin(corner_y / 6.75))
        c.arcs.append((basket, 0, 6.75, -a, a) if s < 0 else (basket, 0, 6.75, 180 - a, 180 + a))
        c.arcs.append((ftx, 0, 1.8, -90, 90) if s < 0 else (ftx, 0, 1.8, 90, 270))
        c.spots.append((basket, 0))
    c.keypoints = {"corner_far_left": (-L, -W), "corner_far_right": (L, -W), "corner_near_right": (L, W),
                   "corner_near_left": (-L, W), "halfway_far": (0, -W), "halfway_near": (0, W), "centre": (0, 0),
                   "ft_left": (-L + ft, 0), "ft_right": (L - ft, 0), "basket_left": (-L + 1.575, 0),
                   "basket_right": (L - 1.575, 0)}
    return c


COURTS = {"futsal": futsal, "basketball": basketball}
