"""Classical, auditable lane-marking detector.

Every stage is a plain OpenCV call with a named parameter in `LaneConfig`, so
each decision the system makes can be traced and justified line by line:

  grayscale + Gaussian blur -> (white top-hat: keep thin bright markings)
  -> Canny -> trapezoidal ROI mask -> HoughLinesP -> slope-based left/right
  separation -> group segments into candidate lines, pick the ego-lane line
  -> weighted fit x = m*y + b through the vanishing point -> temporal
  smoothing (alpha-beta tracker, jump gating, hold-over) -> lateral offset and
  lane-departure warning with hysteresis
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


@dataclass
class LaneConfig:
    # trapezoidal ROI as fractions of the frame (y measured from the top)
    roi_top: float = 0.575            # deep enough to always contain one dash + gap
    roi_bottom: float = 0.92          # above the car's hood
    roi_top_left: float = 0.38
    roi_top_right: float = 0.62
    roi_bottom_left: float = -0.5     # beyond the frame: keeps the flattened line of a
    roi_bottom_right: float = 1.5     # drifting car inside the ROI
    blur_ksize: int = 5
    tophat: bool = True               # white top-hat before Canny: removes wide regions (patches,
    tophat_width_frac: float = 0.09   # shadows, barriers, car bodies) and keeps thin bright markings
    canny_low: int = 50
    canny_high: int = 150
    auto_canny: bool = True           # scale thresholds to the ROI contrast (helps at night)
    work_width: int = 960             # frames are processed at this width (pixel parameters below
    hough_threshold: int = 20         # refer to it), so 640 px phone clips and 1920 px dashcam
    hough_min_len: int = 20           # footage behave the same; results are mapped back
    hough_max_gap: int = 80
    min_abs_slope: float = 0.35       # |dy/dx|: rejects near-horizontal edges (shadows, cars)
    max_abs_slope: float = 6.0
    slope_tolerance: float = 0.35     # max |m - median m| (m = dx/dy) inside one side
    min_span_frac: float = 0.2        # a side's segments must span >= this fraction of the ROI height
    group_gap_frac: float = 0.07      # segments whose bottom-row intercepts are closer than this * width
                                      # belong to the same candidate line
    use_vanishing_point: bool = True  # constrain both lines through the (learned) vanishing point
    smooth_alpha: float = 0.5         # alpha-beta tracker: position gain (1.0 = no smoothing)
    smooth_beta: float = 0.15         # ... velocity gain (follows a drifting car without lag)
    max_jump_frac: float = 0.08       # reject a line this far (* width) from the prediction
    max_missing: int = 12             # frames to hold a line after it disappears
    lane_width_m: float = 3.6         # Egyptian highway lane width used to convert px -> m
    warn_on_m: float = 0.6            # departure warning when |offset| exceeds this
    warn_off_m: float = 0.5           # ... and clears below this (hysteresis)


@dataclass
class Line:
    m: float  # x = m*y + b
    b: float

    def x(self, y):
        return self.m * y + self.b


@dataclass
class LaneResult:
    left: Line | None
    right: Line | None
    raw_left: Line | None
    raw_right: Line | None
    offset_m: float | None
    departure: str                    # none | left | right | unknown
    segments: dict = field(default_factory=dict)
    edges: np.ndarray | None = None


def roi_polygon(cfg: LaneConfig, w: int, h: int) -> np.ndarray:
    return np.array([
        [cfg.roi_bottom_left * w, cfg.roi_bottom * h],
        [cfg.roi_top_left * w, cfg.roi_top * h],
        [cfg.roi_top_right * w, cfg.roi_top * h],
        [cfg.roi_bottom_right * w, cfg.roi_bottom * h],
    ], np.int32)


class LaneDetector:
    def __init__(self, cfg: LaneConfig | None = None):
        self.cfg = cfg or LaneConfig()
        self.reset()

    def reset(self):
        self.state = {"left": None, "right": None}
        self.missing = {"left": 0, "right": 0}
        self.rejected = {"left": 0, "right": 0}
        self.warning = "none"
        self.last_width_px = None
        self._roi_h = 0.0
        self.vp = None
        self._vp_samples = []

    # ---- stage 1-3: edges inside the ROI ---------------------------------
    def edges(self, frame):
        c = self.cfg
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (c.blur_ksize, c.blur_ksize), 0)
        if c.tophat:
            k = max(3, int(c.tophat_width_frac * w))
            blur = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
        mask = np.zeros_like(gray)
        cv2.fillPoly(mask, [roi_polygon(c, w, h)], 255)
        lo, hi = c.canny_low, c.canny_high
        if c.auto_canny:
            # Night frames have far less contrast: scale thresholds to the ROI's
            # spread (bright markings vs dark asphalt), never above the defaults.
            roi_px = blur[mask > 0]
            spread = float(np.percentile(roi_px, 99.5) - np.percentile(roi_px, 50))
            k = np.clip(spread / 120.0, 0.25, 1.0)
            lo, hi = int(lo * k), int(hi * k)
        e = cv2.Canny(blur, lo, hi)
        return cv2.bitwise_and(e, mask)

    # ---- stage 4-5: segments -> one line per side ------------------------
    def segments(self, edges):
        c = self.cfg
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180, c.hough_threshold,
                               minLineLength=c.hough_min_len, maxLineGap=c.hough_max_gap)
        if segs is None:
            return np.empty((0, 4), np.float32), np.empty((0, 4), np.float32)
        segs = segs.reshape(-1, 4).astype(np.float32)
        x1, y1, x2, y2 = segs.T
        dx, dy = x2 - x1, y2 - y1
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = dy / dx
        ok = np.isfinite(slope) & (np.abs(slope) >= c.min_abs_slope) & (np.abs(slope) <= c.max_abs_slope)
        cx = edges.shape[1] / 2
        mid = (x1 + x2) / 2
        left = segs[ok & (slope < 0) & (mid < cx * 1.15)]
        right = segs[ok & (slope > 0) & (mid > cx * 0.85)]
        return left, right

    def _bottom_x(self, segs, yb):
        """Where each segment's line meets the ROI's bottom row."""
        x1, y1, x2, y2 = segs.T
        if self.vp is not None:  # line through the vanishing point and the segment's midpoint
            vx, vy = self.vp
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            return vx + (mx - vx) * (yb - vy) / np.maximum(my - vy, 1e-3)
        m = (x2 - x1) / (y2 - y1)
        return x1 + m * (yb - y1)

    def pick_line_segments(self, segs, side, w, h):
        """Group segments into candidate lines; return the ego-lane line's group.

        Candidates are the groups of segments that meet the bottom row at the
        same x. If the side is being tracked, take the group closest to the
        prediction; otherwise the innermost well-supported group (the ego lane
        line is the first line on each side of the car).
        """
        if len(segs) == 0:
            return segs
        c = self.cfg
        yb = c.roi_bottom * h
        xb = self._bottom_x(segs, yb)
        order = np.argsort(xb)
        xb, segs = xb[order], segs[order]
        L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        cut = np.flatnonzero(np.diff(xb) > c.group_gap_frac * w) + 1
        groups = [(xb[g].mean(), L[g].sum(), g) for g in np.split(np.arange(len(xb)), cut)]
        st = self.state[side]
        if st is not None:
            pred = st["x"][0] + st["v"][0]
            best = min(groups, key=lambda g: abs(g[0] - pred))
        else:
            strong = [g for g in groups if g[1] >= 0.5 * max(gg[1] for gg in groups)]
            best = max(strong, key=lambda g: g[0]) if side == "left" else min(strong, key=lambda g: g[0])
        return segs[best[2]]

    def fit_side(self, segs):
        if len(segs) == 0:
            return None
        x1, y1, x2, y2 = segs.T
        m = (x2 - x1) / (y2 - y1)          # dx/dy: finite for near-vertical lane lines
        med = np.median(m)
        keep = np.abs(m - med) <= self.cfg.slope_tolerance
        if keep.sum() == 0:
            return None
        x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
        L = np.hypot(x2 - x1, y2 - y1)
        ys = np.r_[y1, y2]
        xs = np.r_[x1, x2]
        wts = np.r_[L, L]
        if np.ptp(ys) < self.cfg.min_span_frac * self._roi_h:
            return None  # one short far dash: too little evidence to extrapolate
        if self.vp is not None:
            vx, vy = self.vp
            dy = ys - vy
            mm = float(np.sum(wts * dy * (xs - vx)) / np.sum(wts * dy * dy))  # LS through the VP
            return Line(mm, float(vx - mm * vy))
        mm, bb = np.polyfit(ys, xs, 1, w=np.sqrt(wts))
        return Line(float(mm), float(bb))

    def _update_vp(self, left, right, lseg, rseg):
        """Learn the vanishing point from frames where both lines are well supported."""
        if not self.cfg.use_vanishing_point or left is None or right is None:
            return
        span = lambda s: np.ptp(np.r_[s[:, 1], s[:, 3]]) if len(s) else 0
        if min(span(lseg), span(rseg)) < 0.5 * self._roi_h or abs(left.m - right.m) < 1e-3:
            return
        y = (right.b - left.b) / (left.m - right.m)
        self._vp_samples.append((left.x(y), y))
        self._vp_samples = self._vp_samples[-90:]
        if len(self._vp_samples) >= 15:
            self.vp = tuple(np.median(np.array(self._vp_samples), axis=0))

    # ---- stage 6: temporal smoothing --------------------------------------
    # Each line is tracked by its x at the ROI's bottom and top rows with an
    # alpha-beta (constant-velocity) filter: plain averaging (EMA) lags behind
    # when the car drifts sideways, which is exactly when the warning matters.
    def _smooth(self, side, meas, w, h):
        c = self.cfg
        yb, yt = c.roi_bottom * h, c.roi_top * h
        st = self.state[side]
        if st is not None:  # predict
            st["x"] = st["x"] + st["v"]
        z = None if meas is None else np.array([meas.x(yb), meas.x(yt)])
        if z is not None and st is not None:
            if np.abs(z - st["x"]).max() > c.max_jump_frac * w and self.rejected[side] < 3:
                self.rejected[side] += 1  # likely an outlier: ignore up to 3 frames in a row
                z = None
            else:
                self.rejected[side] = 0
        if z is None:
            self.missing[side] += 1
            if st is not None:
                st["v"] *= 0.85  # coast, slowing down
            if self.missing[side] > c.max_missing:
                self.state[side] = st = None
        else:
            self.missing[side] = 0
            if st is None or c.smooth_alpha >= 1.0:
                self.state[side] = st = {"x": z, "v": np.zeros(2)}
            else:
                r = z - st["x"]
                st["x"] = st["x"] + c.smooth_alpha * r
                st["v"] = st["v"] + c.smooth_beta * r
        if st is None:
            return None
        xb, xt = st["x"]
        m = (xb - xt) / (yb - yt)
        return Line(float(m), float(xb - m * yb))

    # ---- stage 7: offset + departure warning ------------------------------
    def _offset(self, left, right, w, h):
        c = self.cfg
        y = c.roi_bottom * h
        if left is not None and right is not None:
            xl, xr = left.x(y), right.x(y)
            width = xr - xl
            if not 0.25 * w < width < 1.6 * w:
                return None
            self.last_width_px = width
        elif self.last_width_px is not None and (left or right):
            xl = left.x(y) if left else right.x(y) - self.last_width_px
            xr = right.x(y) if right else left.x(y) + self.last_width_px
            width = self.last_width_px
        else:
            return None
        return (w / 2 - (xl + xr) / 2) / width * c.lane_width_m  # + = car right of centre

    def _departure(self, off):
        c = self.cfg
        if off is None:
            return "unknown"
        if self.warning == "none":
            if off > c.warn_on_m:
                self.warning = "right"
            elif off < -c.warn_on_m:
                self.warning = "left"
        elif abs(off) < c.warn_off_m:
            self.warning = "none"
        return self.warning

    def process(self, frame) -> LaneResult:
        """Run on one frame of any size; lines are returned in the frame's own pixels."""
        h0, w0 = frame.shape[:2]
        if self.cfg.work_width and w0 != self.cfg.work_width:
            s = self.cfg.work_width / w0
            small = cv2.resize(frame, (self.cfg.work_width, int(round(h0 * s))),
                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            r = self._process(small)
            up = lambda ln: None if ln is None else Line(ln.m, ln.b / s)  # noqa: E731  x = m*y + b scales b only
            r.left, r.right, r.raw_left, r.raw_right = up(r.left), up(r.right), up(r.raw_left), up(r.raw_right)
            r.segments = {k: np.asarray(v, np.float32) / s for k, v in r.segments.items()}
            if r.edges is not None:
                r.edges = cv2.resize(r.edges, (w0, h0), interpolation=cv2.INTER_NEAREST)
            return r
        return self._process(frame)

    def _process(self, frame) -> LaneResult:
        h, w = frame.shape[:2]
        self._roi_h = (self.cfg.roi_bottom - self.cfg.roi_top) * h
        e = self.edges(frame)
        lseg, rseg = self.segments(e)
        lseg = self.pick_line_segments(lseg, "left", w, h)
        rseg = self.pick_line_segments(rseg, "right", w, h)
        raw_l, raw_r = self.fit_side(lseg), self.fit_side(rseg)
        # sanity: both lines must not cross inside the ROI
        if raw_l and raw_r:
            for y in (self.cfg.roi_top * h, self.cfg.roi_bottom * h):
                if raw_l.x(y) >= raw_r.x(y):
                    raw_l = raw_r = None
                    break
        if self.vp is None or len(self._vp_samples) < 90:
            vp, self.vp = self.vp, None  # learn the VP from unconstrained fits
            self._update_vp(self.fit_side(lseg) if raw_l else None, self.fit_side(rseg) if raw_r else None, lseg, rseg)
            if self.vp is None:
                self.vp = vp
        left = self._smooth("left", raw_l, w, h)
        right = self._smooth("right", raw_r, w, h)
        off = self._offset(left, right, w, h)
        dep = self._departure(off)
        return LaneResult(left, right, raw_l, raw_r, off, dep,
                          segments={"left": lseg, "right": rseg}, edges=e)

    def config_dict(self):
        return asdict(self.cfg)
