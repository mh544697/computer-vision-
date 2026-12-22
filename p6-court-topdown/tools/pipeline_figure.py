#!/usr/bin/env python3
"""6-panel figure of every stage for one court photo.

  python tools/pipeline_figure.py photo.jpg --court basketball -o docs/pipeline.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from court.register import draw_template, floor_mask, line_mask, register  # noqa: E402
from court.templates import COURTS  # noqa: E402
from topdown import canvas_transform, tactical, to_court  # noqa: E402


def panel(img, title, w=560):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((36, w, 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, img]), 0, 8, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--court", choices=list(COURTS), default="basketball")
    ap.add_argument("--feet", help='"x,y;x,y" player feet to project')
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/pipeline.jpg"))
    a = ap.parse_args(argv)
    court = COURTS[a.court]()
    img = cv2.imread(str(a.photo))
    fit = register(img, court, debug=True)
    kind = fit.debug.get("floor_kind", "colour")
    fl = floor_mask(img, kind)
    m = line_mask(img, fl)
    f1 = img.copy()
    f1[fl == 0] //= 3
    lines = img.copy()
    across, along = fit.families
    for k, (rho, th, sup, mid) in enumerate(fit.lines):
        c, s_ = np.cos(th), np.sin(th)
        x0, y0 = c * rho, s_ * rho
        col = (0, 0, 255) if k in across else (255, 120, 0) if k in along else (0, 220, 220)
        cv2.line(lines, (int(x0 - 3000 * s_), int(y0 + 3000 * c)), (int(x0 + 3000 * s_), int(y0 - 3000 * c)), col, 2)
    ov = img.copy()
    T = draw_template(fit.H, court, img.shape, thickness=2)
    ov[T > 0] = (255, 0, 255)
    S, (w, h) = canvas_transform(court)
    top = cv2.warpPerspective(img, S @ np.linalg.inv(fit.H), (w, h))
    players = []
    if a.feet:
        pts = [tuple(float(v) for v in p.split(",")) for p in a.feet.split(";")]
        players = [(xy, "A" if i % 2 == 0 else "B") for i, xy in enumerate(to_court(fit.H, pts).tolist())]
    pans = [panel(f1, "1. floor region"), panel(m, "2. white top-hat line pixels"),
            panel(lines, "3. Hough lines: across (red) / along (blue)"),
            panel(ov, f"4. best template fit (conf {fit.score:.2f})"),
            panel(top, "5. photo warped to the court plane"), panel(tactical(court, players), "6. tactical view, feet projected")]
    def row(ps):
        hm = max(p.shape[0] for p in ps)
        return np.hstack([cv2.copyMakeBorder(p, 0, hm - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in ps])
    rows = [row(pans[:3]), row(pans[3:])]
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
