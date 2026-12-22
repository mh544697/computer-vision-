import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_carpark as M  # noqa: E402
from parking.camera import Camera, look_at, pose_from_ground_points  # noqa: E402
from parking.lot import Bay, Lot  # noqa: E402
from parking.occupancy import Hysteresis, bay_features  # noqa: E402
from parking.pipeline import load_models  # noqa: E402
from parking.stabilize import Stabilizer  # noqa: E402

SAMPLES = ROOT / "samples"


def test_pose_from_ground_points_recovers_camera():
    K = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
    dist = np.array([-0.15, 0.03, 0, 0, 0])
    rvec, tvec = look_at((1.0, -6.0, 15.0), (0.0, 14.0, 0.0))
    cam = Camera(K, dist, rvec, tvec)
    world = [[-13, 4], [13, 4], [13, 9.2], [-13, 9.2], [-13, 20.4], [13, 25.6]]
    rv, tv, err = pose_from_ground_points(world, cam.project(np.array(world, float)), K, dist)
    assert err.max() < 0.01
    assert np.allclose(Camera(K, dist, rv, tv).centre(), cam.centre(), atol=1e-3)


def test_chessboard_calibration_recovers_lens(tmp_path):
    cam = M.true_camera(0)
    M.chessboard_photos(cam, np.random.default_rng(5), tmp_path, n=12)
    from calibrate_camera import calibrate
    est, rms, per, cover = calibrate(sorted(tmp_path.glob("*.jpg")), 9, 6, 0.03)
    assert rms < 0.5
    assert abs(est.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] < 0.01
    assert abs(est.dist[0] - cam.dist[0]) < 0.02


def test_bays_from_rows_and_patches():
    lot = Lot(Lot.from_rows(M.ROWS), M.true_camera(0), M.AISLES)
    assert len(lot.bays) == 30 and lot.bays[0].id == "A1" and lot.bays[-1].id == "C10"
    assert np.allclose(np.ptp(lot.bays[0].world, axis=0), [2.6, 5.2])
    frame = cv2.imread(str(SAMPLES / "setup" / "frame.jpg"))
    p0, p1 = lot.patches(frame), lot.patches(frame, z=1.0)
    assert len(p0) == 30 and p0[0].shape == (64, 32, 3)
    assert not np.array_equal(p0[5], p1[5])          # roof-height plane samples a different place


def test_image_quad_bays_need_no_camera():
    lot = Lot([Bay("1", image=np.array([[100, 100], [140, 100], [150, 180], [95, 180]], float))])
    img = np.zeros((300, 300, 3), np.uint8)
    cv2.fillConvexPoly(img, np.int32([[100, 100], [140, 100], [150, 180], [95, 180]]), (200, 200, 200))
    p = lot.patches(img)[0]
    assert p.mean() > 190                            # sampled entirely inside the quad


def test_features_tell_a_car_from_asphalt():
    rng = np.random.default_rng(0)
    asphalt = np.clip(rng.normal(92, 6, (64, 32, 3)), 0, 255).astype(np.uint8)
    car = asphalt.copy()
    cv2.rectangle(car, (4, 6), (27, 58), (170, 170, 175), -1)
    cv2.rectangle(car, (7, 20), (24, 40), (50, 45, 40), -1)
    fa, fc = bay_features(asphalt, 92.0), bay_features(car, 92.0)
    assert fc[2] > 2 * fa[2]                         # gradient spread


def test_hysteresis_ignores_one_frame_glitches():
    h = Hysteresis(1, start=[0.0])
    states = [h.update([p])[0] for p in [0.0, 0.95, 0.0, 0.0, 0.9, 0.95, 0.95, 0.95]]
    assert states[1] is np.False_ or not states[1]   # one-frame spike: no flip
    assert states[-1]                                # sustained: flips
    assert not any(states[:5])


def test_stabilizer_recovers_a_shift():
    f = cv2.imread(str(SAMPLES / "setup" / "frame.jpg"))
    st = Stabilizer(f)
    g = cv2.warpAffine(f, np.float32([[1, 0, 4], [0, 1, -3]]), (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    dx, dy = st.shift(g)
    assert abs(dx - 4) < 0.6 and abs(dy + 3) < 0.6


def test_end_to_end_on_the_sample_clip():
    from parking_monitor import run
    lot = Lot.load(SAMPLES / "setup" / "lot.json")
    models, thr, _ = load_models(ROOT / "models" / "occupancy.json")
    truth = json.loads((SAMPLES / "clip" / "day.json").read_text())
    Y = np.array([[int(c) for c in r] for r in truth["occupied"]], bool)
    times, S, _ = run(SAMPLES / "clip" / "day.mp4", lot, models, thr, "learned",
                      cv2.imread(str(SAMPLES / "clip" / "empty.jpg")), start=7.5, interval=120)
    assert S.shape == Y.shape
    assert (S == Y).mean() > 0.96
    assert abs(times[1] - times[0] - 120 / 3600) < 1e-9


def test_baselines_are_much_worse_than_the_learned_model():
    from parking_monitor import run
    lot = Lot.load(SAMPLES / "setup" / "lot.json")
    models, thr, _ = load_models(ROOT / "models" / "occupancy.json")
    Y = np.array([[int(c) for c in r] for r in json.loads((SAMPLES / "clip" / "day.json").read_text())["occupied"]], bool)
    _, S, _ = run(SAMPLES / "clip" / "day.mp4", lot, models, thr, "edges")
    assert (S == Y).mean() < 0.9


def test_pklot_adapter(tmp_path):
    src = tmp_path / "pk"
    src.mkdir()
    xml = """<?xml version="1.0"?><parking id="t">
      <space id="1" occupied="1"><contour><point x="10" y="10"/><point x="40" y="10"/>
        <point x="40" y="90"/><point x="10" y="90"/></contour></space>
      <space id="2" occupied="0"><rotatedRect><center x="80" y="50"/><size w="30" h="80"/><angle d="0"/></rotatedRect></space>
    </parking>"""
    for name in ("2012-12-07_10_00_00", "2012-12-07_10_05_00"):
        cv2.imwrite(str(src / f"{name}.jpg"), np.full((120, 120, 3), 90, np.uint8))
        (src / f"{name}.xml").write_text(xml)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "pklot_to_lot.py"), str(src), "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lot = Lot.load(out / "lot.json")
    d = json.loads((out / "day.json").read_text())
    assert [b.id for b in lot.bays] == ["1", "2"] and d["occupied"] == ["10", "10"]
    assert abs(d["start_hour"] - 10.0) < 1e-6 and d["interval_s"] == 300
    q = lot.bays[0].image                                # first side is the short one (bay width)
    assert np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1])


def test_cli_errors_are_clear(tmp_path):
    def cli(*args):
        return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    r = cli("parking_monitor.py", tmp_path / "missing.mp4", "--lot", SAMPLES / "setup" / "lot.json")
    assert r.returncode != 0 and "cannot open" in (r.stderr + r.stdout)
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps({"points": [{"world": [0, 0]}, {"world": [1, 0]}, {"world": [1, 1]}, {"world": [0, 1]}]}))
    r = cli("define_lot.py", "--camera", SAMPLES / "setup" / "camera.json", "--points", pts,
            "--layout", SAMPLES / "setup" / "layout.json", "-o", tmp_path / "lot.json")
    assert r.returncode != 0 and "image positions" in (r.stderr + r.stdout)
