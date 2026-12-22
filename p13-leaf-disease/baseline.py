#!/usr/bin/env python3
"""Classical baseline: colour/texture features + kNN, chosen on validation, scored on test.

  python baseline.py --cache data/cache300 --out runs/baseline

Grid: feature family (colour, texture, colour+texture) x k (1..15) x distance (euclidean,
manhattan, cosine), all chosen on pv_val. Then:
  - pv_test accuracy and per-class recall of the chosen model,
  - field accuracy (PlantDoc photos: a different camera, background and lighting),
  - the shortcut test: the same pipeline on background pixels only (leaf masked out), and on
    the four image corners only (12 % squares, where the leaf mask finds little leaf).
Features are cached in OUT/features_<split>_<region>.npy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from leafdx.classical import FEATURE_SETS, KNN, feature_matrix, select
from leafdx.data import load_split
from leafdx.metrics import summary

KS = [1, 3, 5, 7, 11, 15]
METRICS = ["euclidean", "manhattan", "cosine"]


def _chunk(args):
    x, region = args
    return feature_matrix(x, region=region)


def features_for(cache, split, region, out, workers=2):
    f = out / f"features_{split}_{region}.npy"
    if f.exists():
        return np.load(f)
    x, _, _ = load_split(cache, split)
    chunks = [(np.array(x[i:i + 64]), region) for i in range(0, len(x), 64)]
    with Pool(workers) as pool:
        F = np.concatenate(pool.map(_chunk, chunks))
    np.save(f, F)
    return F


def grid(Ftr, ytr, Fva, yva, families=FEATURE_SETS):
    rows = []
    for fam, k, met in itertools.product(families, KS, METRICS):
        cols = families[fam]
        m = KNN(k, met).fit(select(Ftr, cols), ytr)
        acc = float((m.predict(select(Fva, cols)) == yva).mean())
        rows.append({"features": fam, "k": k, "metric": met, "val_acc": acc})
    return sorted(rows, key=lambda r: -r["val_acc"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    _, ytr, classes = load_split(a.cache, "pv_train")
    _, yva, _ = load_split(a.cache, "pv_val")
    _, yte, _ = load_split(a.cache, "pv_test")
    has_field = (a.cache / "field_x.npy").exists()
    t0 = time.perf_counter()
    res = {"classes": classes}
    for region in ("leaf", "background", "corners", "all"):
        F = {s: features_for(a.cache, s, region, a.out, a.workers) for s in ("pv_train", "pv_val", "pv_test")}
        g = grid(F["pv_train"], ytr, F["pv_val"], yva)
        best = g[0]
        cols = FEATURE_SETS[best["features"]]
        m = KNN(best["k"], best["metric"]).fit(select(F["pv_train"], cols), ytr)
        pred = m.predict(select(F["pv_test"], cols))
        r = {"best": best, "test": summary(yte, pred, len(classes)), "grid_top": g[:10],
             "best_per_family": {fam: next(x for x in g if x["features"] == fam) for fam in FEATURE_SETS}}
        for fam in FEATURE_SETS:                                    # test accuracy of each family's best
            b = r["best_per_family"][fam]
            mm = KNN(b["k"], b["metric"]).fit(select(F["pv_train"], FEATURE_SETS[fam]), ytr)
            b["test_acc"] = float((mm.predict(select(F["pv_test"], FEATURE_SETS[fam])) == yte).mean())
        if has_field and region in ("leaf", "all"):
            _, yfi, _ = load_split(a.cache, "field")
            Ff = features_for(a.cache, "field", region, a.out, a.workers)
            pf = m.predict(select(Ff, cols))
            r["field"] = summary(yfi, pf, len(classes))
        res[region] = r
        print(f"{region:>10}: best {best['features']}, k={best['k']}, {best['metric']}: val {best['val_acc']:.3f}  "
              f"test {r['test']['accuracy']:.3f}  macro-F1 {r['test']['macro_f1']:.3f}"
              + (f"  field {r['field']['accuracy']:.3f}" if "field" in r else ""))
    # how much leaf is in the corner squares (the corner test is only meaningful if little)
    from leafdx.classical import leaf_mask
    x, _, _ = load_split(a.cache, "pv_test")
    fr = []
    for im in x[::5]:
        mk = leaf_mask(np.array(im))
        c = max(4, int(0.12 * mk.shape[0]))
        fr.append(np.mean([mk[:c, :c].mean(), mk[:c, -c:].mean(), mk[-c:, :c].mean(), mk[-c:, -c:].mean()]))
    res["corners_leaf_fraction"] = {"mean": float(np.mean(fr)), "share_of_images_below_5pct": float(np.mean(np.array(fr) < 0.05))}
    print(f"leaf in the corner squares: {np.mean(fr):.1%} of their pixels on average; "
          f"{np.mean(np.array(fr) < 0.05):.0%} of images have < 5 %")
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (a.out / "baseline.json").write_text(json.dumps(res, indent=1))
    print(f"-> {a.out / 'baseline.json'} ({res['seconds']} s)")


if __name__ == "__main__":
    main()
