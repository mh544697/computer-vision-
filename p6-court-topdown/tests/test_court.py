import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from court.register import _batch_homography, _plausible, draw_template, f_score, register  # noqa: E402
from court.templates import basketball, futsal  # noqa: E402
from make_court_views import render  # noqa: E402


def test_futsal_template_geometry():
    c = futsal()
    assert [x for x, _ in c.x_lines()] == [-20.0, -14.0, 0.0, 14.0, 20.0]
    assert [y for y, _ in c.y_lines()] == [-10.0, 10.0]
    # the 3.16 m penalty line joins the tops of the two 6 m quarter circles
    seg = [s for s in c.segments if s[0] == s[2] == -14.0][0]
    assert abs((seg[3] - seg[1]) - 3.16) < 1e-9


def test_basketball_three_point_corner_meets_arc():
    c = basketball()
    corner = [s for s in c.segments if s[1] == s[3] == 6.6 and s[0] < 0][0]
    basket = -14 + 1.575
    assert abs(np.hypot(corner[2] - basket, 6.6) - 6.75) < 1e-9


def test_batch_homography_matches_opencv():
    rng = np.random.default_rng(0)
    src = rng.uniform(-10, 10, (50, 4, 2))
    dst = rng.uniform(0, 1000, (50, 4, 2))
    H, ok = _batch_homography(src, dst)
    for k in range(5):
        Hc = cv2.getPerspectiveTransform(src[k].astype(np.float32), dst[k].astype(np.float32))
        assert np.allclose(H[k] / H[k][2, 2], Hc / Hc[2, 2], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("make,seed", [(basketball, 5), (basketball, 6)])
def test_register_wide_view(make, seed):
    court = make()
    img, gt = render(court, np.random.default_rng(seed))
    Ht = np.array(gt["H_court_to_image"])
    assert _plausible(Ht, court, img.shape)
    fit = register(img, court)
    assert fit is not None and fit.score > 0.5
    # the court's keypoints land within 0.3 m of where they should
    for x, y in court.keypoints.values():
        p = Ht @ [x, y, 1]
        if p[2] <= 0:
            continue
        u, v = p[:2] / p[2]
        if not (0 <= u < img.shape[1] and 0 <= v < img.shape[0]):
            continue
        q = np.linalg.inv(fit.H) @ [u, v, 1]
        assert np.hypot(q[0] / q[2] - x, q[1] / q[2] - y) < 0.3


def test_f_score_prefers_truth():
    court = basketball()
    img, gt = render(court, np.random.default_rng(5))
    Ht = np.array(gt["H_court_to_image"])
    mask = draw_template(Ht, court, img.shape, thickness=2)
    shifted = np.array([[1, 0, 2.0], [0, 1, 0], [0, 0, 1]])  # 2 m off
    assert f_score(Ht, court, mask) > 0.9 > f_score(Ht @ shifted, court, mask)


def test_cli_outputs(tmp_path):
    court = basketball()
    img, gt = render(court, np.random.default_rng(5))
    p = tmp_path / "shot.jpg"
    cv2.imwrite(str(p), img)
    feet = ";".join(f"{q['image_xy'][0]:.1f},{q['image_xy'][1]:.1f}" for q in gt["players"][:3])
    r = subprocess.run([sys.executable, str(ROOT / "topdown.py"), str(p), "--court", "basketball",
                        "--points", feet, "-o", str(tmp_path / "out")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr + r.stdout
    data = json.loads((tmp_path / "out" / "shot_homography.json").read_text())
    for got, true in zip(data["players"], gt["players"][:3]):
        assert np.hypot(got["x_m"] - true["court_xy"][0], got["y_m"] - true["court_xy"][1]) < 0.3
    for suffix in ("_overlay.jpg", "_topdown.jpg", "_tactical.png"):
        assert (tmp_path / "out" / f"shot{suffix}").exists()


def test_click_without_a_screen_explains_instead_of_crashing(tmp_path):
    """On a machine with no display (Colab, SSH) OpenCV's window backend aborts the process.
    --click / --manual must stop with a clear message instead, and never open a window in tests."""
    import os
    court = basketball()
    img, _ = render(court, np.random.default_rng(5))
    p = tmp_path / "shot.jpg"
    cv2.imwrite(str(p), img)
    env = dict(os.environ, COURT_NO_WINDOW="1", DISPLAY="", WAYLAND_DISPLAY="")
    for flag in ("--click", "--manual"):
        r = subprocess.run([sys.executable, str(ROOT / "topdown.py"), str(p), "--court", "basketball", flag,
                            "-o", str(tmp_path / "out")], capture_output=True, text=True, cwd=ROOT, env=env)
        assert r.returncode == 2 and "need a screen" in r.stderr, (flag, r.stderr[-400:])



def test_register_futsal_wide_views():
    """Futsal is the hard case (only two lines run along the court; README: 20/30 on held-out views).
    A single futsal view is too close to the edge for a pass/fail test: OpenCV 5.1 draws the seed-7
    render 668 pixels differently (by at most 6 grey levels) and that alone flips it from a correct fit
    to a wrong one, which the confidence score flags (0.44 < 0.5). So: at least 3 of 4 views right."""
    sys.path.insert(0, str(ROOT))
    from evaluate import grid_error
    court = futsal()
    good = 0
    for seed in (7, 8, 9, 12):
        img, gt = render(court, np.random.default_rng(seed))
        fit = register(img, court)
        if fit is None:
            continue
        err = np.mean(grid_error(fit.H, np.array(gt["H_court_to_image"]), court, img.shape))
        good += bool(err < 0.25 and fit.score > 0.5)
    assert good >= 3, good
