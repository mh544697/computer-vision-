"""Draw the lane overlay, HUD, departure warning and an optional debug inset."""
from __future__ import annotations

import cv2
import numpy as np

from .detector import LaneConfig, LaneResult, roi_polygon


def _text(img, s, org, scale=0.6, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw(frame, res: LaneResult, cfg: LaneConfig, debug=False, fps=None):
    """Draw at the frame's own resolution (sizes are designed for 960 px and scaled)."""
    h, w = frame.shape[:2]
    k = w / 960.0
    if abs(k - 1) > 0.05:
        small = cv2.resize(frame, (960, int(round(h / k))), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)
        sres = LaneResult(*(None if v is None else v for v in (
            _scale_line(res.left, k), _scale_line(res.right, k), _scale_line(res.raw_left, k),
            _scale_line(res.raw_right, k))), res.offset_m, res.departure,
            segments={kk: np.asarray(v, np.float32) / k for kk, v in res.segments.items()},
            edges=None if res.edges is None else cv2.resize(res.edges, (960, int(round(h / k))), interpolation=cv2.INTER_NEAREST))
        drawn = _draw(small, sres, cfg, debug, fps)
        # keep the photo sharp: only the drawn layer is upscaled
        layer = cv2.resize(drawn, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = cv2.resize((cv2.absdiff(drawn, small).max(axis=2) > 6).astype(np.uint8) * 255, (w, h)) > 127
        out = frame.copy()
        out[diff] = layer[diff]
        return out
    return _draw(frame, res, cfg, debug, fps)


def _scale_line(ln, k):
    from .detector import Line
    return None if ln is None else Line(ln.m, ln.b / k)


def _draw(frame, res: LaneResult, cfg: LaneConfig, debug=False, fps=None):
    h, w = frame.shape[:2]
    out = frame.copy()
    yb, yt = cfg.roi_bottom * h, cfg.roi_top * h
    warn = res.departure in ("left", "right")

    if res.left is not None and res.right is not None:
        poly = np.array([[res.left.x(yb), yb], [res.left.x(yt), yt],
                         [res.right.x(yt), yt], [res.right.x(yb), yb]], np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], (40, 40, 230) if warn else (60, 200, 60))
        out = cv2.addWeighted(layer, 0.30, out, 0.70, 0)
    for line, col in ((res.left, (0, 215, 255)), (res.right, (0, 215, 255))):
        if line is not None:
            cv2.line(out, (int(line.x(yb)), int(yb)), (int(line.x(yt)), int(yt)), col, 5, cv2.LINE_AA)

    if debug:
        cv2.polylines(out, [roi_polygon(cfg, w, h)], True, (255, 200, 0), 1, cv2.LINE_AA)
        for segs, col in ((res.segments.get("left", []), (255, 80, 80)), (res.segments.get("right", []), (80, 80, 255))):
            for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4).astype(int):
                cv2.line(out, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        if res.edges is not None:
            inset = cv2.resize(cv2.dilate(res.edges, np.ones((3, 3), np.uint8)), (w // 4, h // 4),
                               interpolation=cv2.INTER_AREA)
            inset = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(inset, (0, 0), (inset.shape[1] - 1, inset.shape[0] - 1), (255, 255, 255), 1)
            out[10:10 + inset.shape[0], w - 10 - inset.shape[1]:w - 10] = inset
            _text(out, "Canny in ROI", (w - 5 - inset.shape[1], 30 + inset.shape[0]), 0.45)

    # HUD: offset gauge
    gx, gy, gw = 20, 30, 220
    cv2.rectangle(out, (gx - 10, gy - 22), (gx + gw + 10, gy + 48), (0, 0, 0), -1)
    cv2.line(out, (gx, gy + 20), (gx + gw, gy + 20), (200, 200, 200), 2)
    for frac in (0.0, 1.0):
        cv2.line(out, (gx + int(frac * gw), gy + 10), (gx + int(frac * gw), gy + 30), (0, 215, 255), 3)
    if res.offset_m is not None:
        pos = 0.5 + res.offset_m / cfg.lane_width_m
        px = gx + int(np.clip(pos, 0, 1) * gw)
        cv2.rectangle(out, (px - 8, gy + 12), (px + 8, gy + 28), (40, 40, 230) if warn else (60, 200, 60), -1)
        _text(out, f"offset {res.offset_m:+.2f} m", (gx, gy), 0.55)
    else:
        _text(out, "offset --", (gx, gy), 0.55)
    status = {"none": "LANE OK", "left": "DEPARTURE LEFT", "right": "DEPARTURE RIGHT", "unknown": "NO LANE"}[res.departure]
    _text(out, status, (gx, gy + 45), 0.55, (80, 80, 255) if warn else (120, 255, 120), 1)
    if fps:
        _text(out, f"{fps:.0f} fps", (gx + gw - 60, gy), 0.45)
    if warn:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (40, 40, 230), 8)
        arrow = "<<< " if res.departure == "left" else ""
        arrow2 = " >>>" if res.departure == "right" else ""
        _text(out, f"{arrow}LANE DEPARTURE{arrow2}", (w // 2 - 150, int(0.2 * h)), 0.9, (60, 60, 255), 2)
    return out
