import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from scanner import detect_document, enhance, homography_dlt, images_to_pdf, order_corners, output_size, warp_document  # noqa: E402
from make_synthetic import make_background, render_photo  # noqa: E402


@pytest.mark.parametrize("angle", [0, 17, 44, 46, 89, 135, 200, 300])
def test_order_corners_any_rotation(angle):
    sq = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = sq @ R.T + 10
    shuffled = pts[np.random.default_rng(angle).permutation(4)]
    o = order_corners(shuffled)
    # clockwise on screen: signed area (shoelace, y down) is positive
    x, y = o[:, 0], o[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    assert np.argmin(o.sum(axis=1)) == 0  # first point is top-left


def test_homography_matches_opencv():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 500, (4, 2)).astype(np.float32)
    src = order_corners(src)
    dst = np.array([[0, 0], [400, 0], [400, 600], [0, 600]], np.float32)
    H = homography_dlt(src, dst)
    Hcv = cv2.getPerspectiveTransform(src, dst)
    assert np.allclose(H / H[2, 2], Hcv / Hcv[2, 2], atol=1e-6)


def test_homography_overdetermined_is_exact_for_noise_free_points():
    H_true = np.array([[1.1, 0.2, 30], [-0.1, 0.9, 12], [1e-4, 2e-4, 1]])
    src = np.random.default_rng(1).uniform(0, 800, (20, 2))
    ph = np.c_[src, np.ones(20)] @ H_true.T
    dst = ph[:, :2] / ph[:, 2:]
    assert np.allclose(homography_dlt(src, dst), H_true, atol=1e-8)


def test_output_size_with_aspect_keeps_orientation():
    portrait = np.array([[0, 0], [100, 0], [100, 150], [0, 150]], float)
    w, h = output_size(portrait, "a4")
    assert h > w and abs(h / w - 297 / 210) < 0.01
    landscape = portrait[:, ::-1]
    w, h = output_size(order_corners(landscape), "id1")
    assert w > h and abs(w / h - 85.6 / 53.98) < 0.01


@pytest.mark.parametrize("seed,kind", [
    (1, "page"), (2, "page"), (4, "page"), (4, "id"), (5, "id"), (9, "id"),
    pytest.param(3, "id", marks=pytest.mark.xfail(
        reason="known limitation: near-white card on a near-white desk, outline too faint", strict=True)),
])
def test_detection_on_synthetic_photo(seed, kind):
    img, _, quad, _ = render_photo(np.random.default_rng(seed), kind)
    det = detect_document(img)
    err = np.linalg.norm(det.corners - order_corners(quad), axis=1).max()
    assert det.method != "none"
    assert err < 0.01 * np.hypot(*img.shape[:2]), f"corner error {err:.1f}px"


def test_full_pipeline_and_pdf(tmp_path):
    img, _, _, _ = render_photo(np.random.default_rng(7), "page")
    det = detect_document(img)
    page, _ = warp_document(img, det.corners, aspect="a4")
    for mode in ("bw", "gray", "color", "none"):
        out = enhance(page, mode)
        assert out.shape[:2] == page.shape[:2]
    p = tmp_path / "scan.png"
    cv2.imwrite(str(p), enhance(page, "bw"))
    pdf = tmp_path / "out.pdf"
    kind = images_to_pdf([p], pdf, searchable=False)
    assert kind == "image-only" and pdf.stat().st_size > 1000


@pytest.mark.parametrize("seed", [100, 103, 106, 109])
def test_thumb_over_a_corner(seed):
    """A hand holding the page hides one corner: the corner is rebuilt from the two edges."""
    img, _, quad, _ = render_photo(np.random.default_rng(seed), "page")
    c = order_corners(quad)[seed % 4]
    cv2.ellipse(img, (int(c[0]), int(c[1])), (70, 45), float(seed), 0, 360, (120, 160, 215), -1, cv2.LINE_AA)
    det = detect_document(img)
    assert np.linalg.norm(det.corners - order_corners(quad), axis=1).max() < 0.01 * np.hypot(*img.shape[:2])


@pytest.mark.parametrize("seed", range(6))
def test_no_document_is_not_invented(seed):
    desk, _ = make_background(np.random.default_rng(seed), 1200, 1600)
    det = detect_document(desk)
    assert det.method == "none" and det.confidence < 0.35


def test_large_photo_is_fast_and_accurate():
    import time
    img, _, quad, _ = render_photo(np.random.default_rng(3), "page")
    big = cv2.resize(img, (3000, 4000), interpolation=cv2.INTER_CUBIC)  # 12 MP
    t = time.perf_counter()
    det = detect_document(big)
    assert time.perf_counter() - t < 3.0
    assert np.linalg.norm(det.corners - order_corners(quad) * 2.5, axis=1).max() < 10


def _run(args, cwd, env=None):
    import os
    import subprocess
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, str(ROOT / "scan.py"), *args], capture_output=True, text=True, cwd=cwd, env=e)


def test_cli_batch_survives_bad_files_and_no_screen(tmp_path):
    """No page found must never open a window (that aborts the process on a server)."""
    photos = tmp_path / "photos"
    photos.mkdir()
    img, _, _, _ = render_photo(np.random.default_rng(1), "page")
    cv2.imwrite(str(photos / "a_page.jpg"), img)
    desk, _ = make_background(np.random.default_rng(2), 1200, 1600)
    cv2.imwrite(str(photos / "b_desk.jpg"), desk)
    (photos / "c_broken.jpg").write_bytes(b"not a jpeg")
    r = _run(["--folder", str(photos), "-o", str(tmp_path / "out"), "--pdf", str(tmp_path / "out" / "book"),
              "--no-ocr"], ROOT, env={"DISPLAY": "", "WAYLAND_DISPLAY": "", "SCAN_NO_WINDOW": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "out" / "book.pdf").exists()          # ".pdf" added
    assert (tmp_path / "out" / "a_page_scan.png").exists()
    assert "no outline found" in r.stdout and "cannot read" in r.stdout


def test_cli_manual_without_screen_explains(tmp_path):
    img, _, _, _ = render_photo(np.random.default_rng(1), "page")
    cv2.imwrite(str(tmp_path / "p.jpg"), img)
    r = _run([str(tmp_path / "p.jpg"), "--manual", "-o", str(tmp_path / "o")], ROOT,
             env={"DISPLAY": "", "WAYLAND_DISPLAY": "", "SCAN_NO_WINDOW": "1"})
    assert r.returncode == 2 and "needs a screen" in r.stderr
