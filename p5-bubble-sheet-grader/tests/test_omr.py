import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omr.analysis import item_analysis  # noqa: E402
from omr.grader import GradeConfig, decide, find_markers, read_sheet  # noqa: E402
from omr.template import Template, make_layout, render  # noqa: E402

CFG = GradeConfig()
D = np.full(5, 0.5)  # darkness for rows where it should not matter


@pytest.mark.parametrize("fills,dark,expect", [
    ([0.0, 0.98, 0.02, 0.0, 0.0], D, "B"),
    ([0.0, 0.0, 0.0, 0.0, 0.0], D, ""),
    ([0.97, 0.99, 0.0, 0.0, 0.0], D, "*"),                         # two clear marks
    ([0.0, 0.0, 0.25, 0.0, 0.0], [0, 0, 0.28, 0, 0], "?"),          # faint mark
    ([0.0, 0.0, 0.15, 0.0, 0.0], [0.08, 0.08, 0.14, 0.08, 0.08], ""),  # light erasure residue only
    ([0.99, 0.0, 0.40, 0.0, 0.0], [0.7, 0.08, 0.35, 0.08, 0.08], "?"),  # clear mark + half-filled one
])
def test_decide(fills, dark, expect):
    r, why = decide(np.array(fills), np.array(dark, float), CFG, "ABCDE")
    assert r == expect
    assert bool(why) == (expect in ("*", "?"))


def test_item_analysis_flags_a_wrong_key():
    rng = np.random.default_rng(0)
    key = "ABCDA"
    ability = rng.normal(0, 1, 60)
    resp = []
    for th in ability:
        row = [k if rng.random() < 1 / (1 + np.exp(-2 * th)) else "E" for k in key]
        resp.append(row)
    bad_key = "ABCDE"  # Q5 keyed with the distractor most weak students pick
    rows = item_analysis(resp, bad_key, "ABCDE")
    assert rows[4]["discrimination"] < 0 and "NEGATIVE" in rows[4]["notes"]
    assert all(r["discrimination"] > 0.2 for r in rows[:4])


@pytest.fixture(scope="module")
def sheet_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("omr")
    t = make_layout("Test", 30, "ABCD", 5)
    t.save(d / "t.json")
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_filled.py"), "--template", str(d / "t.json"),
                    "--n", "6", "--seed", "3", "--out", str(d / "class")], check=True, capture_output=True)
    return d


def test_markers_and_orientation_on_rendered_sheet():
    t = make_layout()
    img = cv2.cvtColor(render(t, 6), cv2.COLOR_GRAY2BGR)
    img = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=(60, 60, 60))
    rot = cv2.rotate(img, cv2.ROTATE_180)
    m, known = find_markers(rot)
    assert known
    # the hollow marker of a 180-degree rotated sheet is at the bottom right of the photo
    assert m[0][0] > rot.shape[1] / 2 and m[0][1] > rot.shape[0] / 2


def test_reads_simulated_class(sheet_set):
    import json
    t = Template.load(sheet_set / "t.json")
    truth = json.loads((sheet_set / "class" / "truth.json").read_text())
    for st in truth["students"]:
        res = read_sheet(cv2.imread(str(sheet_set / "class" / "photos" / st["file"])), t)
        assert res.student_id == st["student_id"]
        for r, ans, cat in zip(res.responses, st["intended"], st["category"]):
            if cat in ("answer", "blank"):
                assert r == ans
            if cat == "multiple":
                assert r == "*"


def test_grade_cli_writes_outputs(sheet_set, tmp_path):
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, str(ROOT / "grade.py"), "--template", str(sheet_set / "t.json"),
                        "--key", str(sheet_set / "class" / "key.txt"), "--folder", str(sheet_set / "class" / "photos"),
                        "-o", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    for f in ("scores.csv", "item_analysis.csv", "review.csv", "item_analysis.png"):
        assert (out / f).exists()
    assert len(list((out / "annotated").glob("*.jpg"))) == 6


# ---- re-check: sheets that must not be graded silently -------------------------
sys.path.insert(0, str(ROOT / "tools"))
from make_filled import PPM, photograph  # noqa: E402

T = Template.load(ROOT / "samples" / "quiz1.json")
PHOTOS = sorted((ROOT / "samples" / "class" / "photos").glob("*.jpg"))


def _photo_of(layout, seed):
    sheet = cv2.cvtColor(render(layout, PPM), cv2.COLOR_GRAY2BGR).astype(np.float32)
    return photograph(sheet, np.random.default_rng(seed))[0]


@pytest.mark.parametrize("q,opts,ids", [(40, "ABCD", 6), (40, "ABCDEF", 6), (40, "ABCDE", 8),
                                         (40, "ABCDE", 0), (30, "ABCDE", 6), (60, "ABCD", 8)])
def test_wrong_template_is_refused(q, opts, ids):
    with pytest.raises(RuntimeError, match="template"):
        read_sheet(_photo_of(make_layout("X", q, opts, ids), 9), T)


def test_blank_sheet_is_flagged():
    r = read_sheet(_photo_of(T, 1), T)
    assert all(x == "" for x in r.responses)
    assert r.flags[0].startswith("no answers marked")


@pytest.mark.parametrize("corner", [0, 1, 2, 3])
def test_hidden_corner_marker_is_recovered_not_misread(corner):
    """A thumb over one marker used to make another square the 4th marker: every answer wrong."""
    img = cv2.imread(str(PHOTOS[0]))
    ref = read_sheet(img, T)
    pts, _ = find_markers(img)
    cv2.ellipse(img, tuple(int(v) for v in pts[corner]), (70, 110), 30, 0, 360, (140, 165, 205), -1)
    r = read_sheet(img, T)
    assert "corner marker hidden" in r.flags[0]
    assert r.student_id == ref.student_id
    # every definite reading is the same (a borderline half-filled mark may go either way
    # between "review" and its intended letter, never to a different letter)
    for a, b in zip(ref.responses, r.responses):
        assert a == b or a in ("*", "?") or b in ("*", "?")
    assert sum(a != b for a, b in zip(ref.responses, r.responses)) <= 2


def test_rotations_resolutions_greyscale():
    img = cv2.imread(str(PHOTOS[1]))
    ref = read_sheet(img, T).responses
    for v in (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(img, cv2.ROTATE_180),
              cv2.resize(img, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA),
              cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)):
        assert read_sheet(v, T).responses == ref


def test_cli_survives_bad_files_and_warns_on_duplicate_ids(tmp_path):
    import shutil
    for p in PHOTOS[:3]:
        shutil.copy(p, tmp_path / p.name)
    shutil.copy(PHOTOS[0], tmp_path / "rescan.jpg")
    (tmp_path / "broken.jpg").write_text("not an image")
    key = (ROOT / "samples" / "class" / "key.txt")
    out = subprocess.run([sys.executable, str(ROOT / "grade.py"), "--template", str(ROOT / "samples" / "quiz1.json"),
                          "--key", str(key), "--folder", str(tmp_path), "-o", str(tmp_path / "res")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "broken.jpg" in out.stdout and "FAILED" in out.stdout
    assert "appears on 2 sheets" in out.stdout
    review = (tmp_path / "res" / "review.csv").read_text()
    assert "same ID on 2 sheets" in review
