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

import make_scene as M  # noqa: E402
from hdr import response as R  # noqa: E402
from hdr.align import align, mtb_shift  # noqa: E402
from hdr.io import load_bracket  # noqa: E402
from hdr.merge import merge  # noqa: E402
from hdr.tonemap import durand, luminance, reinhard  # noqa: E402

S = ROOT / "samples"


@pytest.fixture(scope="module")
def bracket(tmp_path_factory):
    out = tmp_path_factory.mktemp("scene")
    M.main(["--n", "1", "--seed", "5", "--motion", "--out", str(out)])
    meta = json.loads((out / "scene_000.json").read_text())
    ims = [cv2.imread(str(out / f"scene_000_{k}.jpg")) for k in range(3)]
    return ims, meta, np.load(out / "scene_000_radiance.npy")


def stops_error(est, truth):
    Lt, Le = luminance(truth), luminance(est)
    ok = (Lt < 1e5) & (Le > 0)
    s = np.median(Lt[ok] / Le[ok])
    return np.abs(np.log2(Le[ok] * s / Lt[ok]))


def test_alignment_recovers_handheld_shift(bracket):
    ims, meta, _ = bracket
    _, sh = align(ims, 1)
    for (dx, dy), (tx, ty) in zip(sh, meta["shifts_px"]):
        assert abs(dx + tx) <= 1 and abs(dy + ty) <= 1


def test_alignment_keeps_identical_frames_still():
    img = cv2.imread(str(S / "street" / "street_1.jpg"))
    assert mtb_shift(img, img) == (0, 0)
    assert mtb_shift(img, np.zeros_like(img)) == (0, 0)      # a black frame must not 'match' anywhere


def test_parametric_response_matches_the_camera(bracket):
    ims, meta, _ = bracket
    al, _ = align(ims, 1)
    g = R.parametric(al, meta["exposure_times"])
    zt = np.log(np.maximum(np.interp(np.arange(256), meta["crf_z"], meta["crf_x"]), 1e-6))
    d = g.mean(0)[20:236] - zt[20:236]
    assert np.sqrt(np.mean((d - d.mean()) ** 2)) < 0.06
    assert np.all(np.diff(g, axis=1) >= 0)                  # monotone


def test_merge_recovers_radiance_and_deghosting_helps(bracket):
    ims, meta, truth = bracket
    al, _ = align(ims, 1)
    g = R.parametric(al, meta["exposure_times"])
    r0, _ = merge(al, g, meta["exposure_times"], deghost=False)
    r1, dbg = merge(al, g, meta["exposure_times"], deghost=True)
    assert (stops_error(r1, truth) < 1 / 3).mean() > 0.9
    mov = np.zeros(truth.shape[:2], bool)
    for x, y, w, h in meta["motion_boxes"]:
        mov[max(0, y):y + h, max(0, x):x + w] = True
    e0 = np.abs(np.log2(luminance(r0)[mov] / luminance(truth)[mov] * np.median(luminance(truth) / luminance(r0))))
    e1 = np.abs(np.log2(luminance(r1)[mov] / luminance(truth)[mov] * np.median(luminance(truth) / luminance(r1))))
    assert (e1 > 0.5).mean() < 0.5 * (e0 > 0.5).mean()
    assert dbg["ghost_masks"] is not None


def test_no_colour_ring_where_one_channel_is_always_clipped():
    a = np.full((20, 20, 3), 128, np.uint8)
    b = a.copy()
    a[5:15, 5:15] = (255, 200, 200)        # blue clipped in both shots
    b[5:15, 5:15] = (255, 255, 255)
    rad, _ = merge([a, b], R.gamma_response(2.2), [0.01, 0.04])
    px = rad[10, 10]
    assert px[0] >= px[1] * 0.9                 # blue not collapsed to black


def test_tonemaps_are_displayable():
    rad = np.exp(np.random.default_rng(0).normal(0, 3, (60, 80, 3))).astype(np.float32)
    for f in (reinhard, durand):
        out = f(rad)
        assert out.dtype == np.uint8 and out.shape == rad.shape
    L = luminance(rad)
    r = reinhard(rad).mean(2).astype(float)
    assert np.corrcoef(np.log(L).ravel(), r.ravel())[0, 1] > 0.8   # brighter scene -> brighter pixel


def test_bracket_loading(tmp_path):
    for k, v in enumerate((4, 1, 0.25)):
        cv2.imwrite(str(tmp_path / f"m{k}.png"), np.full((8, 8, 3), 50 * (k + 1), np.uint8))
    (tmp_path / "list.txt").write_text("m0.png 4\nm1.png 1\nm2.png 0.25\n")   # OpenCV: value = 1/t
    ims, times, paths = load_bracket([tmp_path])
    assert times == [0.25, 1.0, 4.0] and paths[0].name == "m0.png"
    with pytest.raises(SystemExit):
        load_bracket([tmp_path / "m0.png", tmp_path / "m1.png"])            # no times at all
    cv2.imwrite(str(tmp_path / "big.png"), np.zeros((9, 9, 3), np.uint8))
    with pytest.raises(SystemExit):
        load_bracket([tmp_path / "m0.png", tmp_path / "big.png"], [1, 2])   # sizes differ


def test_cli_on_the_samples(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "hdr_merge.py"), str(S / "street_ghost"), "--deghost", "-o", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["response"] in ("parametric", "parametric-linear", "debevec")
    for f in ("radiance.hdr", "reinhard.jpg", "durand.jpg", "fusion.jpg", "ghosts.jpg", "response.png"):
        assert (tmp_path / f).exists()
    assert cv2.imread(str(tmp_path / "radiance.hdr"), cv2.IMREAD_UNCHANGED).dtype == np.float32
