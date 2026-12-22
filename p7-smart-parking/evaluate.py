#!/usr/bin/env python3
"""Score the occupancy detector against ground truth, with ablations.

  python evaluate.py data/day2 data/day3 --lot out/lot.json --model models/occupancy.json \\
                     --lot-nodist out/lot_nodist.json
  python evaluate.py data/site1 --lot out/lot_site1.json --model models/occupancy.json   # new car park

Each day folder is what tools/make_carpark.py writes (day.mp4, day.json, empty.jpg, first.jpg).
Features are computed once per day and variant; every method + smoothing is then scored on them.

Metrics (bay-frames = every bay in every frame):
  accuracy      share of bay-frames right
  F1            for "occupied"
  count MAE     mean |detected - true| number of occupied bays per frame
  exact count   share of frames where every bay is right (so the free-bay count on a sign is exact)
  exact*        the same, allowing each bay to lag the truth by up to 2 frames (confirmation delay)
  false flips   state changes per bay per day that match no true change within 3 frames
  latency       frames from a true change to the detected change (matched changes only)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from parking.lot import Lot
from parking.occupancy import Hysteresis, Mog2Bays
from parking.pipeline import FeatureExtractor, frames, heights_from_names, load_models


def features_for_day(day, lot, models, stabilize=True, mog=False, empty=True, heights=None):
    ref = lot.reference_image()          # the frame the bays were defined on
    if ref is None:
        ref = cv2.imread(str(day / "first.jpg"))
    emp = cv2.imread(str(day / "empty.jpg")) if empty else None
    heights = heights or heights_from_names(models.get("with_empty", models["base"]).features)
    fx = FeatureExtractor(lot, ref, emp, stabilize, judge=models.get("base"), heights=heights)
    mog2 = Mog2Bays(lot) if mog else None
    X, M, S = [], [], []
    for f in frames(day / "day.mp4"):
        x, sh, _ = fx(f)
        X.append(x)
        S.append(sh)
        if mog2 is not None:
            M.append(mog2.scores(f, sh))
    return np.stack(X), (np.stack(M) if M else None), np.array(S), fx.names


def decide(P, smooth=True):
    if not smooth:
        return P > 0.5
    h = Hysteresis(P.shape[1], start=P[0])
    return np.stack([h.update(p) for p in P])


def flips(Y, D, tol=3):
    """(false flips per bay-day, mean latency in frames of matched changes)."""
    false, lat = 0, []
    for b in range(Y.shape[1]):
        ty = np.flatnonzero(np.diff(Y[:, b].astype(int)) != 0) + 1
        td = np.flatnonzero(np.diff(D[:, b].astype(int)) != 0) + 1
        used = set()
        for t in td:
            cand = [u for u in ty if abs(int(u) - int(t)) <= tol and u not in used and D[t, b] == Y[u, b]]
            if cand:
                u = min(cand, key=lambda u: abs(u - t))
                used.add(u)
                lat.append(t - u)
            else:
                false += 1
    return false / Y.shape[1], (float(np.mean(lat)) if lat else float("nan"))


def metrics(Y, D):
    Y, D = Y.astype(bool), D.astype(bool)
    tp, fp, fn = (Y & D).sum(), (~Y & D).sum(), (Y & ~D).sum()
    ff, lat = flips(Y, D)
    cnt = np.abs(D.sum(1).astype(int) - Y.sum(1).astype(int))
    # the same, but a bay may lag the truth by up to 2 frames (the smoothing's confirmation time)
    ok = (D == Y) | (D == np.vstack([Y[:1], Y[:-1]])) | (D == np.vstack([Y[:2], Y[:-2]]))
    return {"accuracy": float((Y == D).mean()), "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
            "count_mae": float(cnt.mean()), "exact_count": float((cnt == 0).mean()),
            "exact_lag2": float(ok.all(1).mean()), "false_flips": ff, "latency": lat}


def condition_masks(truth, n):
    ev = truth["events"]
    m = {"people in view": np.zeros(n, bool), "car moving in an aisle": np.zeros(n, bool),
         "car half-way into a bay": np.zeros(n, bool)}
    m["people in view"][ev["people"]] = True
    m["car moving in an aisle"][ev["passing"]] = True
    for i, _ in ev["maneuver"]:
        m["car half-way into a bay"][i] = True
    hours = truth["start_hour"] + np.arange(n) * truth["interval_s"] / 3600
    m["low sun (before 09:00 / after 16:00)"] = (hours < 9) | (hours > 16)
    sh = np.hypot(*np.array(truth["shift_px"]).T) if "shift_px" in truth else np.zeros(n)
    m["camera shifted > 3 px"] = sh > 3
    return m


def fmt(r):
    lat = "-" if np.isnan(r["latency"]) else f"{r['latency']:.1f}"
    return (f"{100 * r['accuracy']:6.2f}% {r['f1']:.3f} {r['count_mae']:6.2f} {100 * r['exact_count']:6.1f}% "
            f"{100 * r['exact_lag2']:6.1f}% {r['false_flips']:6.2f} {lat:>5s}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("days", nargs="+", type=Path)
    ap.add_argument("--lot", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path("models/occupancy.json"))
    ap.add_argument("--lot-nodist", type=Path, help="the same lot defined without the lens model (ablation)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    lot = Lot.load(a.lot)
    models, thr, _ = load_models(a.model)
    head = f"{'variant':48s} {'acc':>7s} {'F1':>5s} {'cntMAE':>6s} {'exact':>7s} {'exact*':>7s} {'flips':>6s} {'lat':>5s}"
    results = {}
    for day in a.days:
        truth = json.loads((day / "day.json").read_text())
        Y = np.array([[int(c) for c in r] for r in truth["occupied"]], bool)
        X, M, S, names = features_for_day(day, lot, models, True, mog=True)
        Xn, _, _, _ = features_for_day(day, lot, models, False)
        Xe, _, _, ne = features_for_day(day, lot, models, True, empty=False)
        base, full = models["base"], models.get("with_empty", models["base"])

        def p_lin(m, XX, nm):
            return np.stack([m.proba(x, nm) for x in XX])
        rows = {
            "edge density (threshold) + smoothing": decide(X[..., names.index("edge_density@0m")] > thr["edges"]),
            "MOG2 foreground share + smoothing": decide(M > max(thr["mog2"], 1e-3)),
            "learned, no empty photo, no smoothing": decide(p_lin(base, Xe, ne), False),
            "learned, no empty photo + smoothing": decide(p_lin(base, Xe, ne)),
            "learned + empty photo + smoothing  (FULL)": decide(p_lin(full, X, names)),
            "FULL without stabilisation": decide(p_lin(full, Xn, names)),
            "FULL without smoothing": decide(p_lin(full, X, names), False),
            "FULL without smoothing or stabilisation": decide(p_lin(full, Xn, names), False),
        }
        if a.lot_nodist:
            Xd, _, _, _ = features_for_day(day, Lot.load(a.lot_nodist), models, True)
            rows["FULL without the lens-distortion model"] = decide(p_lin(full, Xd, names))
        print(f"\n== {day}  ({len(Y)} frames x {Y.shape[1]} bays, {Y.mean():.0%} occupied, "
              f"season {truth.get('season')}, site {truth.get('site', 0)})")
        print(head)
        results[str(day)] = {}
        for k, D in rows.items():
            r = metrics(Y, D)
            results[str(day)][k] = r
            print(f"{k:48s} {fmt(r)}")
        D = rows["learned + empty photo + smoothing  (FULL)"]
        print("  FULL by condition (bay-frame accuracy in those frames):")
        for name, mk in condition_masks(truth, len(Y)).items():
            if mk.any():
                print(f"    {name:40s} {mk.sum():4d} frames  {100 * (Y[mk] == D[mk]).mean():6.2f}%")
        if "shift_px" in truth:
            true_sh = np.array(truth["shift_px"])
            err = np.hypot(*(S - true_sh - np.median(S - true_sh, axis=0)).T)   # minus the reference frame's own offset
            print(f"  stabiliser: true sway up to {np.hypot(*true_sh.T).max():.1f} px, estimate error median "
                  f"{np.median(err):.2f} px (95th pct {np.percentile(err, 95):.2f} px)")
    if a.json:
        a.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
