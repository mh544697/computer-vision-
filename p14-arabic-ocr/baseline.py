#!/usr/bin/env python3
"""Classical baseline for the letter classifier: HOG features + kNN and + a linear SVM.

  python baseline.py --cache data/cache --out runs/baseline

HOG (histograms of oriented gradients, 32 px glyph, 4 px cells, 2x2 blocks, 9 orientations)
describes stroke directions; k, the distance and the SVM's C are chosen on the AHCD validation
split. Scored on AHCD test (adult writers not in training) and on Hijja test (children).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from arocr.data import CLASSES, load_split
from arocr.metrics import summary


def hog_features(x, size=32):
    return np.stack([hog(cv2.resize(np.asarray(g), (size, size), interpolation=cv2.INTER_AREA), orientations=9,
                         pixels_per_cell=(4, 4), cells_per_block=(2, 2), feature_vector=True) for g in x]).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--variant", default="norm", choices=["norm", "raw"])
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    F, Y = {}, {}
    names = ["ahcd_train", "ahcd_val", "ahcd_test"] + (["hijja_test"] if (a.cache / f"hijja_{a.variant}_test_y.npy").exists() else [])
    for n in names:
        ds, split = n.split("_")
        x, y, _ = load_split(a.cache, f"{ds}_{a.variant}_{split}")
        F[n], Y[n] = hog_features(x), y
    sc = StandardScaler().fit(F["ahcd_train"])
    Z = {n: sc.transform(f) for n, f in F.items()}
    res = {"variant": a.variant, "feature_dim": int(F["ahcd_train"].shape[1]), "knn_grid": [], "svm_grid": []}
    for k, met in itertools.product([1, 3, 5, 7], ["euclidean", "cosine"]):
        m = KNeighborsClassifier(k, metric=met, weights="distance").fit(Z["ahcd_train"], Y["ahcd_train"])
        res["knn_grid"].append({"k": k, "metric": met, "val_acc": float((m.predict(Z["ahcd_val"]) == Y["ahcd_val"]).mean())})
    print(f"  kNN grid done: best val {max(r['val_acc'] for r in res['knn_grid']):.3f}", flush=True)
    for C in [0.001, 0.01]:                       # primal (more samples than features): minutes, not hours
        m = LinearSVC(C=C, dual=False, max_iter=2000).fit(Z["ahcd_train"], Y["ahcd_train"])
        res["svm_grid"].append({"C": C, "val_acc": float((m.predict(Z["ahcd_val"]) == Y["ahcd_val"]).mean())})
        print(f"  SVM C={C}: val {res['svm_grid'][-1]['val_acc']:.3f}", flush=True)
    bk = max(res["knn_grid"], key=lambda r: r["val_acc"])
    bs = max(res["svm_grid"], key=lambda r: r["val_acc"])
    for name, model, best in (("knn", KNeighborsClassifier(bk["k"], metric=bk["metric"], weights="distance"), bk),
                              ("svm", LinearSVC(C=bs["C"], dual=False, max_iter=2000), bs)):
        model.fit(Z["ahcd_train"], Y["ahcd_train"])
        res[name] = {"best": best, **{n: summary(Y[n], model.predict(Z[n]), len(CLASSES)) for n in names if "test" in n}}
        print(f"HOG + {name} ({best}): AHCD test {res[name]['ahcd_test']['accuracy']:.3f}"
              + (f", Hijja test {res[name]['hijja_test']['accuracy']:.3f}" if "hijja_test" in res[name] else ""))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (a.out / "baseline.json").write_text(json.dumps(res, indent=1))
    print(f"-> {a.out / 'baseline.json'}")


if __name__ == "__main__":
    main()
