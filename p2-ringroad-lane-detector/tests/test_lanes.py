import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from lanes import LaneConfig, LaneDetector, Line, draw, roi_polygon  # noqa: E402
from make_dashcam import render_clip  # noqa: E402


def test_roi_is_a_trapezoid_narrower_at_the_top():
    p = roi_polygon(LaneConfig(), 960, 540)
    assert p.shape == (4, 2)
    assert (p[2, 0] - p[1, 0]) < (p[3, 0] - p[0, 0])
    assert p[1, 1] == p[2, 1] < p[0, 1] == p[3, 1]


def test_slope_split_and_fit_on_drawn_lines():
    img = np.full((540, 960, 3), 90, np.uint8)
    cv2.line(img, (150, 500), (430, 320), (255, 255, 255), 10)   # left line
    cv2.line(img, (820, 500), (540, 320), (255, 255, 255), 10)   # right line
    cv2.line(img, (300, 420), (700, 425), (255, 255, 255), 6)    # near-horizontal distractor
    det = LaneDetector(LaneConfig(use_vanishing_point=False))
    res = det.process(img)
    assert res.raw_left is not None and res.raw_right is not None
    assert res.raw_left.m < 0 < res.raw_right.m
    assert abs(res.raw_left.x(500) - 150) < 12 and abs(res.raw_right.x(500) - 820) < 12


def test_departure_hysteresis():
    det = LaneDetector()
    seq = [0.0, 0.55, 0.65, 0.58, 0.52, 0.45, -0.7, -0.55, -0.4]
    out = [det._departure(o) for o in seq]
    assert out == ["none", "none", "right", "right", "right", "none", "left", "left", "none"]
    assert det._departure(None) == "unknown"


def test_line_eval():
    ln = Line(m=0.5, b=10)
    assert ln.x(100) == 60


@pytest.mark.parametrize("night", [False, True])
def test_tracks_synthetic_clip(night):
    frames, gt, _ = render_clip(seed=5 if not night else 15, n_frames=150, night=night)
    det = LaneDetector()
    good = 0
    for f, g in zip(frames, gt):
        r = det.process(f)
        row = g["rows"]["0.92"]
        if r.left is not None and r.right is not None:
            err = max(abs(r.left.x(row["y"]) - row["left"]), abs(r.right.x(row["y"]) - row["right"]))
            good += err < 15
    assert good / len(frames) > 0.8, f"only {good}/{len(frames)} accurate frames"
    out = draw(frames[-1], r, det.cfg, debug=True)
    assert out.shape == frames[-1].shape


def _good_frames(frames, gt, scale):
    """Frames whose two lane lines are within 15 px (in original pixels) of the truth at row 0.92."""
    det = LaneDetector()
    good, f, r = 0, None, None
    for f, g in zip(frames, gt):
        if scale != 1.0:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        r = det.process(f)
        row = g["rows"]["0.92"]
        if r.left is not None and r.right is not None:
            y = row["y"] * scale
            err = max(abs(r.left.x(y) - row["left"] * scale), abs(r.right.x(y) - row["right"] * scale)) / scale
            good += err < 15
    return good, f, r, det


@pytest.fixture(scope="module")
def clip_and_native():
    frames, gt, _ = render_clip(seed=5, n_frames=120, night=False)
    return frames, gt, _good_frames(frames, gt, 1.0)[0]


@pytest.mark.parametrize("scale", [0.6667, 2.0])
def test_same_behaviour_at_other_resolutions(scale, clip_and_native):
    """640x360 phone clips and 1920x1080 dashcam footage are processed at 960 px internally,
    so they should track the lanes as well as the native 960x540 clip does.

    Compared with the native run rather than a fixed bar: on this synthetic clip the native rate is
    79-81% depending on the OpenCV build, so a fixed 80% bar flips on a single frame."""
    frames, gt, native = clip_and_native
    good, f, r, det = _good_frames(frames, gt, scale)
    assert good >= native - 6, f"{good}/120 at x{scale} vs {native}/120 native"
    assert good / len(frames) >= 0.75
    out = draw(f, r, det.cfg, debug=True)
    assert out.shape == f.shape


def test_no_lanes_reports_unknown_not_a_warning():
    det = LaneDetector()
    rng = np.random.default_rng(0)
    for _ in range(30):
        r = det.process(np.clip(rng.normal(90, 8, (540, 960, 3)), 0, 255).astype(np.uint8))
    assert r.departure == "unknown" and r.left is None and r.right is None
