#!/usr/bin/env python3
"""How much training data, and which classifier? (README tables)

  python tools/compare_training.py --lot out/lot.json --train data/day1 data/day4 data/day5 --test data/day2 data/day3

Features are computed once per day (two heights + empty-photo features); then logistic
regression is trained on 1, 2 and 3 days, and three non-linear classifiers on all of them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import decide, features_for_day, metrics  # noqa: E402
from parking.lot import Lot  # noqa: E402
from parking.pipeline import load_models  # noqa: E402


def truth(day):
    return np.array([[int(c) for c in r] for r in json.loads((day / "day.json").read_text())["occupied"]], bool)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path("models/occupancy.json"), help="only used to vet empty photos")
    ap.add_argument("--train", nargs="+", type=Path, required=True)
    ap.add_argument("--test", nargs="+", type=Path, required=True)
    a = ap.parse_args(argv)
    lot = Lot.load(a.lot)
    models, _, _ = load_models(a.model)
    F = {}
    for d in a.train + a.test:
        X, _, _, names = features_for_day(d, lot, models, True)
        F[d] = X
        print(f"  features: {d}", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    def score(clf, train):
        X = np.concatenate([F[d].reshape(-1, F[d].shape[-1]) for d in train])
        y = np.concatenate([truth(d).ravel() for d in train])
        sc = StandardScaler().fit(X)
        clf.fit(sc.transform(X), y)
        out = []
        for d in a.test:
            P = clf.predict_proba(sc.transform(F[d].reshape(-1, X.shape[1])))[:, 1].reshape(F[d].shape[:2])
            out.append(metrics(truth(d), decide(P)))
        return out

    def row(name, res):
        print(f"{name:42s} " + "  ".join(f"{100 * r['accuracy']:6.2f}% (exact* {100 * r['exact_lag2']:4.1f}%)" for r in res))
    print(f"\n{'':42s} " + "  ".join(f"{str(d):>26s}" for d in a.test))
    lr = lambda: LogisticRegression(max_iter=3000, class_weight="balanced")  # noqa: E731
    for k in range(1, len(a.train) + 1):
        row(f"logistic regression, {k} training day(s)", score(lr(), a.train[:k]))
    row("MLP 32 hidden, all days", score(MLPClassifier((32,), alpha=1e-3, max_iter=400, early_stopping=True,
                                                       random_state=0), a.train))
    row("MLP 64-32 hidden, all days", score(MLPClassifier((64, 32), alpha=1e-3, max_iter=400, early_stopping=True,
                                                          random_state=0), a.train))
    row("gradient boosting, all days", score(HistGradientBoostingClassifier(max_iter=300, random_state=0), a.train))
    return 0


if __name__ == "__main__":
    sys.exit(main())
