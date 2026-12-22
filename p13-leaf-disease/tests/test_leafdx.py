"""Fast, offline tests: a toy dataset of drawn leaves and random-weight networks (LEAFDX_PRETRAINED=0)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ["LEAFDX_PRETRAINED"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leafdx.classical import KNN, feature_matrix, leaf_mask  # noqa: E402
from leafdx.data import CLASSES, build_cache, canonical, dedupe, load_split, scan, split  # noqa: E402
from leafdx.metrics import summary  # noqa: E402


def draw_leaf(rng, cls_idx, size=96):
    """Grey background, a green leaf; each class gets its own spot colour and count."""
    img = np.full((size, size, 3), rng.integers(100, 140), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 4), int(rng.integers(0, 180)), 0, 360,
                (40, 150 + int(rng.integers(-20, 20)), 50), -1)
    col = [(200, 60, 30), (90, 60, 20), (230, 210, 40), (20, 20, 20), (240, 240, 240)][cls_idx % 5]
    for _ in range(2 + 2 * (cls_idx // 5)):
        c = (int(size / 2 + rng.integers(-15, 15)), int(size / 2 + rng.integers(-10, 10)))
        cv2.circle(img, c, int(rng.integers(3, 6)), col, -1)
    return img


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    rng = np.random.default_rng(0)
    names = ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
             "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"]
    for i, n in enumerate(names):
        d = root / "pv" / n
        d.mkdir(parents=True)
        for k in range(12):
            cv2.imwrite(str(d / f"{k}.jpg"), cv2.cvtColor(draw_leaf(rng, CLASSES.index(canonical(n))), cv2.COLOR_RGB2BGR))
    for n in ["Tomato leaf bacterial spot", "Tomato leaf"]:
        d = root / "field" / n
        d.mkdir(parents=True)
        for k in range(6):
            cv2.imwrite(str(d / f"{k}.jpg"), cv2.cvtColor(draw_leaf(rng, CLASSES.index(canonical(n))), cv2.COLOR_RGB2BGR))
    cache = root / "cache"
    import tools.prepare_data as prep
    prep.main(["--plantvillage", str(root / "pv"), "--plantdoc", str(root / "field"), "--out", str(cache), "--size", "96",
               "--fractions", "0.5", "0.25", "0.25"])
    return root, cache


def test_class_names_from_every_source():
    assert canonical("Tomato___Spider_mites Two-spotted_spider_mite") == "spider_mites"
    assert canonical("Tomato leaf") == "healthy"
    assert canonical("Tomato_Bacterial_spot") == "bacterial_spot"
    assert canonical("Tomato mold leaf") == "leaf_mold"
    assert canonical("Tomato___Tomato_Yellow_Leaf_Curl_Virus") == "yellow_leaf_curl_virus"
    assert canonical("Potato___Early_blight", crop="tomato") == "early_blight"     # scan() filters the crop


def test_scan_skips_other_crops_and_dedupes(tmp_path):
    for n in ["Tomato___healthy", "Potato___healthy"]:
        (tmp_path / n).mkdir()
        cv2.imwrite(str(tmp_path / n / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "Tomato___healthy" / "b.jpg").write_bytes((tmp_path / "Tomato___healthy" / "a.jpg").read_bytes())
    items = scan(tmp_path)
    assert len(items) == 2 and all("Tomato" in str(p) for p, _ in items)
    kept, dup = dedupe(items)
    assert len(kept) == 1 and dup == 1


def test_split_is_stratified_and_disjoint():
    items = [(f"{c}_{i}", c) for c in CLASSES for i in range(20)]
    parts = split(items, (0.6, 0.2, 0.2), seed=1)
    sets = [set(p for p, _ in v) for v in parts.values()]
    assert sum(len(s) for s in sets) == len(items) and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert all(sum(c == k for _, c in parts["train"]) == 12 for k in CLASSES)


def test_leaf_mask_keeps_dark_lesions():
    img = np.full((128, 128, 3), 120, np.uint8)
    cv2.ellipse(img, (64, 64), (45, 30), 0, 0, 360, (40, 160, 50), -1)
    cv2.circle(img, (64, 64), 8, (30, 25, 20), -1)                       # a dark lesion in the middle
    truth = np.zeros((128, 128), np.uint8)
    cv2.ellipse(truth, (64, 64), (45, 30), 0, 0, 360, 1, -1)
    m = leaf_mask(img)
    assert m[64, 64]
    assert (m & truth.astype(bool)).sum() / (m | truth.astype(bool)).sum() > 0.9


def test_classical_features_and_knn_separate_easy_classes():
    rng = np.random.default_rng(1)
    X = np.stack([draw_leaf(rng, c) for c in (0, 2) for _ in range(15)])
    y = np.repeat([0, 1], 15)
    F = feature_matrix(X, size=96)
    idx = rng.permutation(30)
    m = KNN(3).fit(F[idx[:20]], y[idx[:20]])
    assert (m.predict(F[idx[20:]]) == y[idx[20:]]).mean() >= 0.9


def test_metrics_summary():
    s = summary([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], 4, prob=np.eye(4)[[0, 1, 1, 1, 2]])
    assert s["accuracy"] == pytest.approx(0.8) and s["recall"][0] == pytest.approx(0.5) and s["recall"][3] is None
    assert s["confusion"][0][1] == 1 and s["top3_accuracy"] == 1.0


def test_lr_schedules():
    from leafdx.engine import TrainConfig, lr_factor
    c = TrainConfig(epochs=10, warmup_epochs=1, scheduler="cosine")
    f = [lr_factor(c, s, 100) for s in range(100)]
    assert f[0] < 0.2 and max(f) == pytest.approx(1.0, abs=0.02) and f[-1] < 0.01
    st = TrainConfig(epochs=10, warmup_epochs=0, scheduler="step")
    assert lr_factor(st, 10, 100) == 1.0 and lr_factor(st, 70, 100) == pytest.approx(0.1) and lr_factor(st, 95, 100) == pytest.approx(0.01)
    oc = TrainConfig(epochs=10, scheduler="onecycle")
    g = [lr_factor(oc, s, 100) for s in range(100)]
    assert g[0] == pytest.approx(1 / 25) and int(np.argmax(g)) == 30 and g[-1] < 0.01


def test_transfer_strategies_train_more_and_more():
    from leafdx.models import Net, count_params, set_strategy
    n = {s: count_params(set_strategy(Net("mobilenetv3_large_100", 10, pretrained=False), s), trainable_only=True)
         for s in ("frozen", "partial", "full")}
    assert n["frozen"] < n["partial"] < n["full"]
    net = set_strategy(Net("resnet18d", 10, pretrained=False), "frozen").train()
    assert not net.backbone.bn1.training and net.head.training               # frozen BatchNorm stays in eval


def test_param_groups_discriminative_lr():
    from leafdx.models import Net, param_groups, set_strategy
    net = set_strategy(Net("resnet18d", 10, pretrained=False), "full")
    g = param_groups(net, 1e-3, backbone_lr_mult=0.1, layer_decay=0.5)
    lrs = sorted({round(x["lr"], 10) for x in g})
    assert max(lrs) == pytest.approx(1e-3) and pytest.approx(1e-4) in lrs and min(lrs) < 1e-5


def test_linear_head_learns_separable_features():
    from leafdx.probe import head_proba, train_head
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (50, 16)) + 3, rng.normal(0, 1, (50, 16)) - 3])
    y = np.repeat([0, 1], 50)
    head, _, div = train_head(X, y, 2, 1e-2, "adam", epochs=10)
    assert not div and (head_proba(head, X).argmax(1) == y).mean() > 0.97
    _, _, div = train_head(np.full_like(X, np.nan), y, 2, 1e-2, "sgd", epochs=2)
    assert div                                                               # a NaN loss is reported, not hidden


def test_runner_end_to_end_and_report(toy, tmp_path):
    from leafdx.experiments import Runner
    import report
    root, cache = toy
    r = Runner(cache, tmp_path / "runs", "tiny")
    r.run("backbones")
    r.run("finetune")
    r.run("few_shot_field")
    n = len(r.done)
    r2 = Runner(cache, tmp_path / "runs", "tiny")                             # resume: nothing re-runs
    r2.run("backbones")
    assert len(r2.done) == n
    rows = [json.loads(x) for x in (tmp_path / "runs" / "results.jsonl").read_text().splitlines()]
    ft = [x for x in rows if x.get("kind") == "finetune"]
    assert len(ft) == 9 and all("test" in x and "field" in x for x in ft)
    report.Report(tmp_path / "runs", tmp_path / "docs", cache).write()
    md = (tmp_path / "docs" / "RESULTS.md").read_text()
    assert "Fine-tuning" in md and (tmp_path / "docs" / "finetune.png").exists()


def test_predict_cli_with_a_checkpoint(toy, tmp_path):
    import torch
    import predict as pr
    from leafdx.engine import TrainConfig, train
    root, cache = toy
    x, y, classes = load_split(cache, "pv_train")
    xv, yv, _ = load_split(cache, "pv_val")
    cfg = TrainConfig(backbone="mobilenetv3_large_100", input_size=64, epochs=1, batch_size=8)
    net, _, _ = train(cfg, {"train": (x, y), "val": (xv, yv)}, len(classes), log=lambda *_: None)
    ck = tmp_path / "m.pt"
    torch.save({"state": net.state_dict(), "backbone": cfg.backbone, "classes": classes, "input_size": 64}, ck)
    img = root / "pv" / "Tomato___healthy" / "0.jpg"
    assert pr.main([str(img), "--checkpoint", str(ck)]) == 0
    assert pr.main([str(tmp_path / "nothing_here.jpg"), "--checkpoint", str(ck)]) == 1


def test_build_cache_survives_a_broken_file(tmp_path):
    good = tmp_path / "a.jpg"
    cv2.imwrite(str(good), np.zeros((40, 60, 3), np.uint8))
    bad = tmp_path / "b.jpg"
    bad.write_bytes(b"not a jpeg")
    build_cache([(good, "healthy"), (bad, "healthy")], tmp_path / "c", "s", size=32)
    x, y, _ = load_split(tmp_path / "c", "s")
    assert x.shape == (2, 32, 32, 3) and list(y) == [CLASSES.index("healthy")] * 2
