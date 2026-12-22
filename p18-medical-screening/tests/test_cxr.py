"""Fast offline tests on the synthetic stand-in (random-weight networks, CXR_PRETRAINED=0)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ["CXR_PRETRAINED"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cxr.data import parse_name, patient_split  # noqa: E402
from cxr.metrics import at_threshold, average_precision, choose_threshold, ece, fit_temperature, roc_auc  # noqa: E402


def test_file_names_give_label_patient_and_subtype():
    assert parse_name(Path("x/PNEUMONIA/person12_bacteria_3.jpeg")) == (1, "person12", "bacteria")
    assert parse_name(Path("x/PNEUMONIA/person7_virus_14.jpeg")) == (1, "person7", "virus")
    assert parse_name(Path("x/NORMAL/NORMAL2-IM-1427-0001.jpeg"))[:2] == (0, "im1427")
    assert parse_name(Path("x/NORMAL/IM-0115-0001.jpeg"))[:2] == (0, "im0115")


def test_patient_split_never_leaks():
    items = [(f"f{i}", int(p % 3 != 0), f"p{p}", "none") for p in range(40) for i in range(1 + p % 3)]
    tr, va = patient_split(items, 0.2, seed=3)
    assert not ({x[2] for x in tr} & {x[2] for x in va}) and len(tr) + len(va) == len(items)
    assert {x[1] for x in va} == {0, 1}


def test_ranking_metrics_match_definitions():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(y * 0.8, 1), 1)                                   # with ties
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-9)
    s2 = rng.normal(y, 1)
    assert average_precision(y, s2) == pytest.approx(average_precision_score(y, s2), abs=1e-9)


def test_thresholds_chosen_on_one_set():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = 1 / (1 + np.exp(-rng.normal(2 * y - 1, 1)))
    t95 = choose_threshold(y, s, "sens95")
    assert at_threshold(y, s, t95)["sensitivity"] >= 0.95
    ty = choose_threshold(y, s, "youden")
    m = at_threshold(y, s, ty)
    assert m["sensitivity"] + m["specificity"] >= at_threshold(y, s, 0.9)["sensitivity"] + at_threshold(y, s, 0.9)["specificity"]
    assert t95 <= ty


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    z = rng.normal(2 * y - 1, 1.5)
    logits = np.c_[np.zeros_like(z), 4 * z]                                   # 4x too confident
    T = fit_temperature(logits, y)
    p = lambda L: np.exp(L[:, 1]) / np.exp(L).sum(1)                         # noqa: E731
    assert 3 < T < 5 and ece(y, p(logits / T)) < ece(y, p(logits))


def test_focal_loss_and_balanced_sampler():
    from cxr.engine import FocalLoss, loader, make_transform
    logits = torch.randn(16, 2)
    y = torch.randint(0, 2, (16,))
    assert FocalLoss(0.0)(logits, y).item() == pytest.approx(torch.nn.functional.cross_entropy(logits, y).item(), rel=1e-5)
    x = np.zeros((400, 32, 32), np.uint8)
    yy = np.r_[np.zeros(40, int), np.ones(360, int)]                          # 1:9 imbalance
    dl = loader(x, yy, make_transform("none", 32, (0.5,) * 3, (0.5,) * 3, False), 100, True, balanced=True)
    share = np.mean([float(b[1].float().mean()) for b in dl])
    assert 0.38 < share < 0.62


def test_occlusion_finds_the_evidence():
    from cxr.explain import border_share, occlusion

    class Spot(torch.nn.Module):                                             # "pneumonia" = bright upper-left square
        mean, std = (0.5,) * 3, (0.5,) * 3

        def forward(self, x):
            v = x[:, 0, 8:24, 8:24].mean((1, 2))
            return torch.stack([-4 * v, 4 * v], 1)
    img = np.zeros((64, 64), np.uint8)
    img[8:24, 8:24] = 255
    heat, base = occlusion(Spot(), img, size=64, patch=8, stride=4)
    assert base > 0.9 and heat[8:24, 8:24].mean() > 5 * abs(heat[40:, 40:].mean()) + 1e-6
    assert 0 <= border_share(heat) <= 1


def test_gradcam_on_a_cnn():
    from cxr.explain import gradcam
    from cxr.models import Net
    cam = gradcam(Net("mobilenetv3_large_100", 2, pretrained=False), np.random.default_rng(0).integers(0, 255, (96, 96), dtype=np.uint8), 96)
    assert cam.shape == (96, 96) and cam.min() >= 0 and cam.max() <= 1


def test_end_to_end_on_synthetic(tmp_path):
    import analysis
    import predict as pr
    import report
    import tools.make_synthetic_cxr as syn
    import tools.prepare_data as prep
    from cxr.experiments import Runner
    syn.main(["--out", str(tmp_path / "syn"), "--patients", "36"])
    prep.main(["--root", str(tmp_path / "syn"), "--out", str(tmp_path / "cache"), "--size", "96", "--val-frac", "0.25"])
    r = Runner(tmp_path / "cache", tmp_path / "runs", "tiny", save_checkpoints=True)
    r.run("finetune")
    r.run("imbalance")
    rows = [json.loads(x) for x in (tmp_path / "runs" / "results.jsonl").read_text().splitlines()]
    ok = [x for x in rows if not x.get("diverged")]
    assert ok and all({"auroc", "at_youden", "at_sens95"} <= set(x["test"]) for x in ok)
    assert any("bacteria" in x.get("test_by_subtype", {}) for x in ok)
    analysis.main(["--runs", str(tmp_path / "runs"), "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "docs")])
    report.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "docs"), "--synthetic"])
    md = (tmp_path / "docs" / "RESULTS.md").read_text()
    assert "SYNTHETIC" in md and (tmp_path / "docs" / "explain.png").exists()
    xr = next((tmp_path / "syn" / "chest_xray" / "test").rglob("*.jpeg"))
    assert pr.main([str(xr), "--runs", str(tmp_path / "runs")]) == 0
