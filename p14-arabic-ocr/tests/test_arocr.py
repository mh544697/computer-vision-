"""Fast offline tests: fake AHCD/Hijja files in the real formats, drawn glyphs, random-weight networks."""
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ["AROCR_PRETRAINED"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arocr.data import CLASSES, INDEX_OF_GLYPH, load_ahcd, load_hijja, normalise, save_split  # noqa: E402
from arocr.words import LEXICON, decode, render_word, segment  # noqa: E402


def glyph(c, rng, size=32):
    """A drawn 'letter': a body depending on the class, plus 0-3 dots above or below."""
    img = np.zeros((size, size), np.uint8)
    cv2.ellipse(img, (16, 18), (6 + c % 5, 3 + c % 3), (c * 13) % 180, 0, 300, 255, 2)
    for k in range(c % 4):
        cv2.circle(img, (12 + 4 * k, 7 if c % 2 else 28), 1, 255, -1)
    return np.roll(img, rng.integers(-2, 3), axis=1)


def test_letters_and_lexicon():
    assert len(CLASSES) == 28 and CLASSES[0] == "alef" and CLASSES[-1] == "yeh"
    assert len(LEXICON) > 50 and all(all(ch in INDEX_OF_GLYPH for ch in w) for w in LEXICON)


def test_loaders_read_the_real_formats(tmp_path):
    rng = np.random.default_rng(0)
    imgs = np.stack([glyph(c % 28, rng) for c in range(56)])
    labels = np.arange(56) % 28 + 1
    a = tmp_path / "ahcd"
    a.mkdir()
    with zipfile.ZipFile(a / "Arabic Handwritten Characters Dataset CSV.zip", "w") as z:
        for part in ("Train", "Test"):
            buf = io.StringIO()
            np.savetxt(buf, imgs.transpose(0, 2, 1).reshape(len(imgs), -1), fmt="%d", delimiter=",")   # stored transposed
            z.writestr(f"csv{part}Images 13440x1024.csv", buf.getvalue())
            z.writestr(f"csv{part}Label 13440x1.csv", "\n".join(str(v) for v in labels))
    d = load_ahcd(a)
    assert d["train"][0].shape == (56, 32, 32) and np.array_equal(d["train"][0], imgs)   # transposed back
    assert d["train"][1].min() == 0 and d["train"][1].max() == 27
    h = tmp_path / "hijja"
    h.mkdir()
    lab29 = np.r_[labels, [29, 29]]
    im29 = np.concatenate([imgs, imgs[:2]])
    with zipfile.ZipFile(h / "CSV.zip", "w") as z:
        for split in ("train", "test"):
            z.writestr(f"X_{split}.csv", ",".join(f"pixel{i}" for i in range(1024)) + "\n" +
                       "\n".join(",".join(str(v) for v in row) for row in im29.reshape(len(im29), -1)))
            z.writestr(f"y_{split}.csv", "label\n" + "\n".join(str(v) for v in lab29))
            z.writestr(f"__MACOSX/._X_{split}.csv", "junk")
    dh = load_hijja(h)
    assert len(dh["train"][1]) == 56 and dh["train"][1].max() == 27                     # hamza dropped


def test_normalise_centres_and_enlarges_a_small_glyph():
    img = np.zeros((32, 32), np.uint8)
    cv2.circle(img, (5, 6), 3, 255, -1)
    cv2.circle(img, (5, 12), 1, 255, -1)                                               # a dot below
    n = normalise(img, 64)
    ys, xs = np.nonzero(n > 60)
    assert abs((ys.min() + ys.max()) / 2 - 32) < 4 and abs((xs.min() + xs.max()) / 2 - 32) < 4
    assert ys.max() - ys.min() > 35


def test_segment_keeps_dots_with_their_letter_and_reads_right_to_left():
    img = np.zeros((60, 160), np.uint8)
    cv2.line(img, (130, 15), (130, 45), 255, 3)                                        # rightmost: an alef-like stroke
    cv2.ellipse(img, (85, 38), (14, 6), 0, 0, 180, 255, 3)                             # a beh-like body ...
    cv2.circle(img, (85, 54), 2, 255, -1)                                              # ... with its dot below
    cv2.ellipse(img, (35, 38), (14, 6), 0, 0, 180, 255, 3)                             # a theh-like body ...
    for x in (30, 36, 33):
        cv2.circle(img, (x, 20 if x != 33 else 15), 2, 255, -1)                        # ... with three dots above
    seg = segment(img, ink_is_dark=False)
    assert len(seg) == 3
    assert seg[0][0] > seg[1][0] > seg[2][0]                                           # right to left
    assert seg[2][2].shape[0] > 20 and seg[1][2].shape[0] > 15                         # dots kept with their bodies


def test_photo_style_input_is_inverted():
    img = np.full((300, 400), 230, np.uint8)
    cv2.line(img, (300, 80), (300, 220), 30, 8)
    cv2.line(img, (150, 80), (150, 220), 30, 8)
    assert len(segment(img)) == 2                                                      # dark ink on light paper


def test_lexicon_decoding_fixes_one_letter():
    word = "قلم"
    p = np.full((3, 28), 0.01)
    for k, ch in enumerate(word):
        p[k, INDEX_OF_GLYPH[ch]] = 0.6
    p[1, INDEX_OF_GLYPH["ك"]] = 0.7                                                     # the classifier misreads the lam
    p /= p.sum(1, keepdims=True)
    raw, lex, _ = decode(p)
    assert raw != word and lex == word


def test_render_word_then_segment():
    rng = np.random.default_rng(1)
    pools = {c: np.stack([glyph(c, rng) for _ in range(5)]) for c in range(28)}
    ok = 0
    for w in LEXICON[:20]:
        img, labels, spans = render_word(w, pools, rng)
        assert len(spans) == len(labels) == len(w)
        assert all(a[0] > b[0] for a, b in zip(spans, spans[1:]))                      # placed right to left
        ok += len(segment(img, ink_is_dark=False)) == len(w)
    assert ok >= 17


def test_models_scratch_and_strategies():
    from arocr.models import Net, count_params, set_strategy
    small = Net("smallcnn", 28)
    assert count_params(small) < 1e6
    full = count_params(set_strategy(Net("scratch:mobilenetv3_large_100", 28), "full"), trainable_only=True)
    frozen = count_params(set_strategy(Net("mobilenetv3_large_100", 28), "frozen"), trainable_only=True)
    assert frozen < 0.05 * full


def test_thickness_augmentation_changes_strokes():
    import torch
    from arocr.engine import RandomThickness
    img = torch.zeros(3, 32, 32, dtype=torch.uint8)
    img[:, 10:22, 15] = 255
    out = RandomThickness(p=1.0)(img)
    assert (out > 0).sum() != (img > 0).sum()


@pytest.fixture(scope="module")
def toy_cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    rng = np.random.default_rng(2)
    for ds in ("ahcd", "hijja"):
        for split, n in (("train", 6), ("val", 2), ("test", 3)):
            x = np.stack([normalise(glyph(c, rng), 64) for c in range(28) for _ in range(n)])
            y = np.repeat(np.arange(28), n)
            for v in ("raw", "norm"):
                save_split(cache, f"{ds}_{v}_{split}", x, y)
    return cache


def test_runner_report_and_word_evaluation(toy_cache, tmp_path):
    from arocr.experiments import Runner
    import report
    import evaluate_words
    r = Runner(toy_cache, tmp_path / "runs", "tiny", save_checkpoints=True)
    r.run("lr_sweep")
    r.run("cross_dataset")
    rows = [json.loads(x) for x in (tmp_path / "runs" / "results.jsonl").read_text().splitlines()]
    assert {tuple(x["config"]["train_on"]) for x in rows} >= {("ahcd",), ("hijja",), ("ahcd", "hijja")}
    assert all("ahcd_test" in x and "hijja_test" in x for x in rows if not x.get("diverged"))
    n = len(r.done)
    Runner(toy_cache, tmp_path / "runs", "tiny").run("lr_sweep")
    assert len(Runner(toy_cache, tmp_path / "runs", "tiny").done) == n                 # resumed, nothing re-run
    net, ck, _ = evaluate_words.load_best(tmp_path / "runs")
    x, y, _ = __import__("arocr.data", fromlist=["load_split"]).load_split(toy_cache, "ahcd_raw_test")
    res, ex = evaluate_words.evaluate(net, ck, {c: x[y == c] for c in range(28)}, 6, np.random.default_rng(0))
    assert 0 <= res["word_acc_lexicon"] <= 1 and res["n"] == 6 and ex
    report.Report(tmp_path / "runs", tmp_path / "docs").write()
    assert "Adults -> children" in (tmp_path / "docs" / "RESULTS.md").read_text()
