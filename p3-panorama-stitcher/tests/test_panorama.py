import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panorama import Stitcher, fit_homography, ransac  # noqa: E402
from panorama.crop import largest_valid_rect  # noqa: E402
from panorama.geometry import apply, focal_from_homography, from_cylinder, to_cylinder  # noqa: E402


def test_dlt_matches_opencv_on_noisy_points():
    rng = np.random.default_rng(0)
    H = np.array([[0.9, 0.05, 40], [-0.03, 1.1, -12], [2e-4, -1e-4, 1]])
    src = rng.uniform(0, 1000, (60, 2))
    dst = apply(H, src) + rng.normal(0, 0.3, (60, 2))
    ours = fit_homography(src, dst)
    cv, _ = cv2.findHomography(src, dst, 0)
    # algebraic (ours) vs geometric (OpenCV) least squares: same mapping to well under a pixel
    assert np.abs(apply(ours, src) - apply(cv, src)).max() < 0.2
    assert np.abs(apply(ours, src) - apply(H, src)).mean() < 0.3


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(1)
    H = np.array([[1.0, 0.1, 200], [0.0, 1.0, 5], [1e-4, 0, 1]])
    src = rng.uniform(0, 800, (200, 2))
    dst = apply(H, src) + rng.normal(0, 0.5, (200, 2))
    bad = rng.choice(200, 80, replace=False)
    dst[bad] = rng.uniform(0, 1200, (80, 2))
    M, inl = ransac(src, dst)
    assert inl[bad].sum() <= 2 and inl.sum() >= 115
    assert np.abs(apply(M, src[~np.isin(np.arange(200), bad)]) - apply(H, src[~np.isin(np.arange(200), bad)])).max() < 2


def test_focal_from_rotation_homography():
    f = 900.0
    K = np.diag([f, f, 1.0])
    a = np.radians(25)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    b = np.radians(4)
    R = R @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    assert abs(focal_from_homography(K @ R @ np.linalg.inv(K)) - f) < 1.0


def test_cylinder_round_trip():
    pts = np.random.default_rng(2).uniform(0, 1000, (50, 2))
    c = np.array([500.0, 400.0])
    q = to_cylinder(pts, 800.0, c)
    x, y, ok = from_cylinder(q[:, 0], q[:, 1], 800.0, c)
    assert ok.all() and np.allclose(np.c_[x, y], pts, atol=1e-6)


def test_largest_valid_rect_inside_mask():
    m = np.zeros((300, 500), np.uint8)
    cv2.fillPoly(m, [np.array([[20, 40], [480, 10], [470, 290], [30, 260]])], 255)
    x0, y0, x1, y1 = largest_valid_rect(m)
    assert (m[y0:y1, x0:x1] > 0).mean() > 0.995
    assert (x1 - x0) * (y1 - y0) > 0.7 * (m > 0).sum()


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    out = tmp_path_factory.mktemp("views")
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_views.py"), "--n", "4", "--seed", "21",
                    "--distractor", "--out", str(out)], check=True, capture_output=True)
    return out


def test_stitch_finds_order_and_rejects_distractor(views):
    truth = json.loads((views / "truth.json").read_text())
    files = sorted(p.name for p in views.glob("IMG_*.jpg"))
    res = Stitcher().stitch([cv2.imread(str(views / f)) for f in files])
    reg = res.registration
    assert [files[k] for k in reg.order] == truth["order_left_to_right"]
    assert files.index(truth["distractor"]) in reg.discarded
    assert abs(reg.focal - truth["focal_px"]) / truth["focal_px"] < 0.06
    assert reg.rms_after < 1.5
    assert res.panorama.shape[1] > 2 * 1280 and res.mask.mean() > 250  # wide, and fully valid after cropping


@pytest.mark.parametrize("blend", ["none", "feather", "multiband"])
def test_two_image_planar_stitch(views, blend):
    truth = json.loads((views / "truth.json").read_text())
    a, b = truth["order_left_to_right"][:2]
    res = Stitcher(blend=blend, projection="plane").stitch([cv2.imread(str(views / b)), cv2.imread(str(views / a))])
    assert res.registration.order == [1, 0]
    assert res.panorama.shape[1] > 1.4 * 1280


def test_debug_figures_use_the_registration_keypoints(tmp_path):
    """--debug once re-detected the features to draw the matches. The pipeline detects on a
    cylinder-warped copy, so the lists differ: the match figures showed wrong lines, and on this
    set (a photo is discarded) the indices ran past the end of the list and the run crashed."""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_views import main as make_views
    make_views(["--n", "4", "--overlap", "0.4", "--seed", "7104", "--distractor", "--out", str(tmp_path / "set")])
    r = subprocess.run([sys.executable, str(ROOT / "stitch.py"), "--folder", str(tmp_path / "set"), "-o",
                        str(tmp_path / "pano.jpg"), "--debug", str(tmp_path / "dbg")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-1500:]
    assert list((tmp_path / "dbg").glob("matches_*.jpg"))
