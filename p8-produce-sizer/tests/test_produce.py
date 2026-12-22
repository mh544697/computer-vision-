import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_produce as M  # noqa: E402
from evaluate import match, truth_masks  # noqa: E402
from produce.geometry import Camera, conic_points, ellipsoid_quadric, outline_conic, projection, sampson  # noqa: E402
from produce.measure import fit_ellipsoid, height_corrected_centre, naive_size, outline_points  # noqa: E402
from produce.reference import locate  # noqa: E402
from produce.ripeness import Ripeness  # noqa: E402
from produce.sizer import grade, measure_photo  # noqa: E402

S = ROOT / "samples"
CAM = Camera.load(S / "camera.json")


def test_outline_conic_matches_ray_cast_silhouette():
    """The quadric -> conic projection must agree with the renderer's ray-cast silhouette."""
    cam = M.phone()
    maps = M.distortion_maps(cam)
    img, tr, ids = M.render_photo(np.random.default_rng(3), cam, maps, "date", 3, (25, 30))
    P = projection(cam.K, tr["rvec"], tr["tvec"])
    it = tr["items"][0]
    # the truth's card-frame pose of the fruit
    C = outline_conic(P, ellipsoid_quadric(it["x_card"], it["y_card"], it["a"], it["b"], it["c"], 0.0))
    assert C.shape == (3, 3)
    pts, _ = outline_points(ids + 1, 1)
    ip = cam.undistort_points(pts)
    L, Wd, ctr, ang = naive_size(ip, _plane_h(cam, tr))
    f = fit_ellipsoid(ip, P, height_corrected_centre(ctr, _cam_c(tr), it["c"]), L, Wd, ang, it["c"] / it["b"])
    assert abs(2 * f["a"] - it["length_mm"]) < 0.6 and abs(2 * f["b"] - it["width_mm"]) < 0.6
    assert np.abs(sampson(outline_conic(P, ellipsoid_quadric(f["x"], f["y"], f["a"], f["b"], f["c"], f["yaw"])), ip)).mean() < 0.5


def _plane_h(cam, tr):
    from produce.geometry import plane_homography
    return plane_homography(cam.K, tr["rvec"], tr["tvec"])


def _cam_c(tr):
    from produce.geometry import camera_centre
    return camera_centre(tr["rvec"], tr["tvec"])


def test_conic_points_lie_on_the_conic():
    P = np.array([[1000.0, 0, 800, 0], [0, 1000, 600, 0], [0, 0, 1, 400]])
    C = outline_conic(P, ellipsoid_quadric(10, -5, 30, 20, 18, 0.4))
    pts = conic_points(C)
    assert pts is not None and np.abs(sampson(C, pts)).max() < 1e-6


def test_naive_back_projection_overestimates_round_fruit():
    img = cv2.imread(str(S / "photos" / "tomato_oblique.jpg"))
    tr = json.loads((S / "truth" / "tomato_oblique.json").read_text())
    res = measure_photo(img, CAM, "tomato")
    m, _ = match(res, truth_masks(tr, img.shape[:2]))
    assert len(m) >= 3
    naive = np.mean([f.naive_length_mm - tr["items"][i]["length_mm"] for f, i, _ in m])
    fit = np.mean([abs(f.length_mm - tr["items"][i]["length_mm"]) for f, i, _ in m])
    assert naive > 5 and fit < 3


def test_card_and_aruco_references():
    q, rvec, tvec, err, *_ = locate(cv2.imread(str(S / "photos" / "tomato_001.jpg")), CAM, "card")
    assert err < 2.5
    tr = json.loads((S / "truth" / "tomato_001.json").read_text())
    assert np.abs(np.sort(q, 0) - np.sort(np.array(tr["card_corners_image"]), 0)).max() < 3
    q2, *_ = locate(cv2.imread(str(S / "photos" / "tomato_paper_aruco.jpg")), CAM, "aruco")
    assert q2.shape == (4, 2)


def test_white_card_on_white_paper_is_refused_with_advice():
    img = cv2.imread(str(S / "photos" / "tomato_paper_aruco.jpg"))
    try:
        measure_photo(img, CAM, "tomato", reference="card")
        raise AssertionError("should not find a card")
    except RuntimeError as e:
        assert "aruco" in str(e).lower()


def test_dates_sizes_and_ripeness():
    rip = Ripeness.load(ROOT / "models" / "ripeness.json")
    img = cv2.imread(str(S / "photos" / "date_003.jpg"))
    tr = json.loads((S / "truth" / "date_003.json").read_text())
    res = measure_photo(img, CAM, "date", rip)
    ign = {i for i, it in enumerate(tr["items"]) if it.get("cut_by_frame")}
    m, _ = match(res, truth_masks(tr, img.shape[:2]), ign)
    assert len(m) >= len(tr["items"]) - len(ign) - 1
    assert np.mean([abs(f.length_mm - tr["items"][i]["length_mm"]) for f, i, _ in m]) < 2.5
    assert np.mean([f.stage == tr["items"][i]["stage"] for f, i, _ in m]) >= 0.7


def test_grades():
    assert grade("tomato", 60) == "57-67" and grade("tomato", 110) == "102+"
    assert grade("date", 29) == "S <30" and grade("date", 55) == "XL 50+"


def test_cli_batch_survives_bad_files(tmp_path):
    for n in ("tomato_001.jpg", "date_001.jpg"):
        (tmp_path / n).write_bytes((S / "photos" / n).read_bytes())
    (tmp_path / "broken.jpg").write_text("not an image")
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((1200, 1600, 3), 200, np.uint8))
    r = subprocess.run([sys.executable, str(ROOT / "size_produce.py"), "--folder", str(tmp_path), "--kind", "tomato",
                        "--camera", str(S / "camera.json"), "-o", str(tmp_path / "out")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "broken.jpg" in r.stdout and "not measured" in r.stdout
    assert (tmp_path / "out" / "fruit.csv").exists() and (tmp_path / "out" / "summary.png").exists()


def test_camera_calibration_from_samples():
    from calibrate_camera import calibrate
    cam, rms, per, cover = calibrate(sorted((S / "calib").glob("*.jpg")), 9, 6, 0.025)
    assert rms < 0.3 and abs(cam.K[0, 0] - 1350) < 10 and abs(cam.dist[0] + 0.10) < 0.01
