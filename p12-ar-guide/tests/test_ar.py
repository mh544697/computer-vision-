"""Tests against exact ground truth: single frames rendered by the tour generator."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_tour as mt  # noqa: E402
from ar.camera import Camera, rotation_angle_deg  # noqa: E402
from ar.markers import ImageFinder, MarkerSet, rect_object, square_object  # noqa: E402
from ar.pose import OneEuro, Tracker, rot_dist_deg, solve  # noqa: E402
from ar.render import Renderer  # noqa: E402


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    rng = np.random.default_rng(7)
    objs, poses = mt.objects(rng)
    wall = mt.wall_texture(rng)
    cam = mt.tour_camera()
    maps = mt.distortion_maps(cam)
    assets = tmp_path_factory.mktemp("assets")
    (assets / "exhibits.json").write_text(json.dumps(mt.exhibits_json()))
    cv2.imwrite(str(assets / "label_glass.png"), mt.label_image())

    def shot(eye, target, seed=0, **kw):
        R, t = mt.look_at(eye, target)
        img = mt.render(objs, wall, R, t, maps, np.random.default_rng(seed), **kw)
        return img, R, t

    def truth(R, t, key):
        Rm, cm = poses[key]
        return R @ Rm, R @ cm + t

    return {"cam": cam, "shot": shot, "truth": truth, "assets": assets, "exhibits": mt.exhibits_json()}


def _ms(scene):
    return MarkerSet(scene["exhibits"], scene["assets"])


def test_aruco_pose_matches_truth(scene):
    mx, my = mt.ARUCO[7]
    img, R, t = scene["shot"]((mx + 300, 1500, 1100), (mx, my, 0))
    dets = {d.key: d for d in _ms(scene)(img)}
    assert "aruco:7" in dets
    sols = solve(dets["aruco:7"], scene["cam"])
    assert sols and sols[0][2] < 1.0                               # reprojection error px
    Rt, tt = scene["truth"](R, t, "aruco:7")
    Re = cv2.Rodrigues(sols[0][0])[0]
    assert rotation_angle_deg(Rt, Re) < 1.5
    assert np.linalg.norm(sols[0][1] - tt) / np.linalg.norm(tt) < 0.01


def test_image_marker_found_and_refined_to_about_a_pixel(scene):
    cx, cy = mt.LABEL["centre"]
    img, R, t = scene["shot"]((cx - 150, 1450, 650), (cx, cy, 0))
    det = [d for d in _ms(scene)(img) if d.key == "image:label_glass"]
    assert len(det) == 1 and not det[0].tracked
    Rt, tt = scene["truth"](R, t, "image:label_glass")
    q = scene["cam"].project(rect_object(210, 148), cv2.Rodrigues(Rt)[0], tt)
    assert np.mean(np.linalg.norm(q - det[0].corners, axis=1)) < 2.5


def test_ecc_tracks_the_label_when_features_fail(scene):
    cx, cy = mt.LABEL["centre"]
    ref = cv2.imread(str(scene["assets"] / "label_glass.png"))
    f = ImageFinder("label_glass", ref, 210, 148)
    img, _, _ = scene["shot"]((cx - 150, 1450, 650), (cx, cy, 0))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert f(g)
    # a slightly moved, blurred frame: break the feature matcher on purpose, ECC must carry it
    img2, R2, t2 = scene["shot"]((cx - 146, 1452, 652), (cx, cy, 0), seed=1)
    g2 = cv2.GaussianBlur(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    f.min_inliers = 10 ** 6
    det = f(g2)
    assert len(det) == 1 and det[0].tracked
    Rt, tt = scene["truth"](R2, t2, "image:label_glass")
    q = scene["cam"].project(rect_object(210, 148), cv2.Rodrigues(Rt)[0], tt)
    assert np.mean(np.linalg.norm(q - det[0].corners, axis=1)) < 3.0


def test_label_not_found_where_it_is_not(scene):
    mx, my = mt.ARUCO[21]                                         # far from the label
    img, _, _ = scene["shot"]((mx, 1500, 900), (mx, my, 0))
    keys = {d.key for d in _ms(scene)(img)}
    assert "image:label_glass" not in keys
    assert "aruco:21" in keys


def test_ippe_ambiguity_two_hypothesis_tracking_stops_the_flips():
    """A 100 mm marker 3 m away, tilted 25 deg: noise makes the best fit alternate between the two
    IPPE poses (the overlay flips); following both and keeping the lower recent error does not."""
    from ar.markers import Detection
    cam = Camera(np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]]), np.zeros(5), (1280, 720))
    obj = square_object(100.0)
    rv = np.array([0.0, np.radians(25), 0.0])
    tv = np.array([0.0, 0.0, 3000.0])
    c0 = cam.project(obj, rv, tv)
    wrong, wrong_raw = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        tr, tr_raw = Tracker(cam, disambiguate=True), Tracker(cam, disambiguate=False)
        for _ in range(100):
            d = Detection("aruco:1", c0 + rng.normal(0, 0.5, (4, 2)), obj)
            assert len(solve(d, cam)) == 2
            wrong.append(rot_dist_deg(tr.update([d])["aruco:1"].rvec, rv) > 30)
            wrong_raw.append(rot_dist_deg(tr_raw.update([d])["aruco:1"].rvec, rv) > 30)
    assert np.mean(wrong_raw) > 0.15                 # the problem is real
    assert np.mean(wrong) < np.mean(wrong_raw) / 2.5


def test_one_euro_constant_and_step():
    f = OneEuro(30, min_cutoff=1.0, beta=0.0)
    for _ in range(5):
        assert np.allclose(f(np.array([3.0, -1.0])), [3.0, -1.0])
    ys = [f(np.array([10.0, -1.0]))[0] for _ in range(60)]
    assert all(a <= b + 1e-9 for a, b in zip(ys, ys[1:])) and ys[0] < 10 and abs(ys[-1] - 10) < 0.1


def test_tracker_holds_then_drops_a_lost_marker():
    cam = Camera.guess(1280, 720)
    obj = square_object(100.0)
    from ar.markers import Detection
    d = Detection("aruco:2", cam.project(obj, np.array([0.3, 0.2, 0.0]), np.array([0, 0, 900.0])), obj)
    tr = Tracker(cam, hold=3)
    tr.update([d])
    for k in range(1, 4):
        assert tr.update([])["aruco:2"].age == k
    assert "aruco:2" not in tr.update([])


def test_camera_for_size():
    cam = Camera(np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]]), np.zeros(5), (1280, 720))
    c2, same = cam.for_size(1920, 1080)
    assert same and np.allclose(c2.K[0], [1500, 0, 960]) and np.allclose(c2.K[1], [0, 1500, 540])
    _, same = cam.for_size(1440, 1080)
    assert not same


def test_renderer_puts_the_card_above_the_marker(scene):
    mx, my = mt.ARUCO[3]
    img, R, t = scene["shot"]((mx, 1500, 1000), (mx, my + 150, 0))
    cam = scene["cam"]
    ms = _ms(scene)
    dets = ms(img)
    tracks = Tracker(cam).update(dets)
    out = Renderer(cam, scene["exhibits"]).draw(img, tracks, dets)
    d = [x for x in dets if x.key == "aruco:3"][0]
    top = d.corners[:, 1].min()
    above = np.abs(out.astype(int) - img.astype(int)).sum(axis=2)[: int(top) - 5]
    below = np.abs(out.astype(int) - img.astype(int)).sum(axis=2)[int(d.corners[:, 1].max()) + 5:]
    assert (above > 30).mean() > 0.03 and (below > 30).mean() < 0.002


def test_calibration_recovers_the_lens(tmp_path):
    import calibrate_camera
    cam = mt.tour_camera()
    mt.chessboard_photos(cam, np.random.default_rng(5), tmp_path, n=9)
    est, rms, per, cover = calibrate_camera.calibrate(sorted(tmp_path.glob("*.jpg")), 9, 6, 0.03)
    assert rms < 0.5 and len(per) == 9
    assert abs(est.K[0, 0] / cam.K[0, 0] - 1) < 0.01
    assert abs(est.dist[0] - cam.dist[0]) < 0.02


def test_guide_cli_on_a_short_clip(scene, tmp_path):
    import ar_guide
    mx, my = mt.ARUCO[12]
    vw = cv2.VideoWriter(str(tmp_path / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (mt.W, mt.H))
    for k in range(12):
        img, _, _ = scene["shot"]((mx + 200 + 5 * k, 1500, 1000), (mx, my, 0), seed=k)
        vw.write(img)
    vw.release()
    cam_path = tmp_path / "camera.json"
    scene["cam"].save(cam_path)
    rc = ar_guide.main([str(tmp_path / "clip.mp4"), "--exhibits", str(scene["assets"] / "exhibits.json"),
                        "--calib", str(cam_path), "-o", str(tmp_path / "out.mp4")])
    assert rc == 0 and (tmp_path / "out.mp4").stat().st_size > 10000
    log = json.loads((tmp_path / "out.json").read_text())
    assert log["summary"]["aruco:12"]["seconds"] >= 0.3
    assert sum("aruco:12" in f["poses"] for f in log["frames"]) >= 11


def test_guide_on_photos_and_bad_inputs(scene, tmp_path):
    import ar_guide
    mx, my = mt.ARUCO[3]
    img, _, _ = scene["shot"]((mx, 1500, 900), (mx, my, 0))
    (tmp_path / "in").mkdir()
    cv2.imwrite(str(tmp_path / "in" / "a.jpg"), img)
    (tmp_path / "in" / "broken.jpg").write_bytes(b"not an image")
    rc = ar_guide.main([str(tmp_path / "in"), "--exhibits", str(scene["assets"] / "exhibits.json"),
                        "-o", str(tmp_path / "out")])
    assert rc == 0 and (tmp_path / "out" / "a_ar.jpg").exists()
    log = json.loads((tmp_path / "out" / "log.json").read_text())
    assert log["summary"]["aruco:3"]["photos"] == 1 and log["warnings"]          # no calibration -> warned
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        ar_guide.main([str(tmp_path / "empty"), "--exhibits", str(scene["assets"] / "exhibits.json")])


def test_visit_summary_counts_separate_visits():
    import ar_guide
    s = ar_guide.visit_summary({"aruco:3": list(range(0, 30)) + list(range(100, 115))}, {"aruco:3": {"title": "A"}}, 30)
    assert s["aruco:3"]["visits"] == 2 and s["aruco:3"]["seconds"] == 1.5 and s["aruco:3"]["first_s"] == 0.0
