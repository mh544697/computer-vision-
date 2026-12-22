#!/usr/bin/env python3
"""Score the sizer against ground truth, with ablations.

  python evaluate.py data/tomato_top data/tomato_oblique data/date_top data/date_oblique \\
                     --camera out/camera.json --ripeness models/ripeness.json

Each folder: photos/ + truth/ from tools/make_produce.py (the reference type is read from the
truth). A detected fruit matches a true one when their masks overlap with IoU >= 0.5.

Variants: full pipeline | naive plane back-projection (same run) | without GrabCut refinement |
without the lens-distortion model | ripeness without white balance (same masks).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from produce.geometry import Camera
from produce.ripeness import Ripeness, colour_features
from produce.sizer import grade, measure_photo


def truth_masks(tr, shape):
    out = []
    for it in tr["items"]:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.int32(it["contour"])], 1)
        out.append(m.astype(bool))
    return out


def match(res, gts, ignore=()):
    """[(fruit, truth index, IoU)] greedy by IoU, and the number of detections that belong to
    ignored truth (fruit cut by the frame edge: flagged by the pipeline, not scored)."""
    pairs = []
    for f in res.fruits:
        pm = res.labels == f.label
        for i, g in enumerate(gts):
            inter = (pm & g).sum()
            if inter:
                pairs.append(((pm | g).sum() and inter / (pm | g).sum(), f, i))
    pairs.sort(key=lambda t: -t[0])
    used_f, used_t, out = set(), set(), []
    for iou, f, i in pairs:
        if iou < 0.5 or f.label in used_f or i in used_t:
            continue
        used_f.add(f.label)
        used_t.add(i)
        if i not in ignore:
            out.append((f, i, iou))
    ignored = len([1 for iou, f, i in pairs if i in ignore and iou >= 0.3 and f.label not in {g.label for g, _, _ in out}])
    return out, ignored


def run_set(folder, cam, rip, variants):
    tps = sorted((folder / "truth").glob("*.json"))
    R = {v: {"tp": 0, "pred": 0, "true": 0, "true_found": 0, "rows": [], "ref_fail": [], "ious": []} for v in variants}
    for tp in tps:
        img = cv2.imread(str(folder / "photos" / (tp.stem + ".jpg")))
        tr = json.loads(tp.read_text())
        gts = truth_masks(tr, img.shape[:2])
        ignore = {i for i, it in enumerate(tr["items"]) if it.get("cut_by_frame")}
        ref = tr.get("reference", "card")
        for v in variants:
            c = Camera(cam.K, np.zeros(5) if v == "no_lens" else cam.dist, cam.size)
            R[v]["true"] += len(gts) - len(ignore)
            try:
                res = measure_photo(img, c, tr["kind"], rip, use_grabcut=(v != "no_grabcut"), reference=ref,
                                    marker_mm=tr.get("marker_mm") or 40.0)
            except RuntimeError:
                R[v]["ref_fail"].append(tr["table"])
                continue
            matched, n_ign = match(res, gts, ignore)
            R[v]["pred"] += len(res.fruits) - n_ign
            R[v]["true_found"] += len(gts) - len(ignore)
            for f, i, iou in matched:
                it = tr["items"][i]
                R[v]["tp"] += 1
                R[v]["ious"].append(iou)
                row = {"tilt": tr["tilt_deg"], "table": tr["table"], "L": it["length_mm"], "W": it["width_mm"],
                       "fitL": f.length_mm, "fitW": f.width_mm, "naiveL": f.naive_length_mm, "naiveW": f.naive_width_mm,
                       "stage": it["stage"], "pred_stage": f.stage, "touching": "touching" in " ".join(f.flags)}
                if v == "full" and rip is not None:
                    row["stage_no_wb"] = rip.predict(tr["kind"], colour_features(img, res.labels == f.label, np.ones(3)))[0]
                R[v]["rows"].append(row)
    return R


def size_stats(rows, key_l, key_w):
    eL = np.array([r[key_l] - r["L"] for r in rows])
    eW = np.array([r[key_w] - r["W"] for r in rows])
    rel = np.abs(eL) / np.array([r["L"] for r in rows])
    return eL, eW, rel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--ripeness", type=Path, default=Path("models/ripeness.json"))
    ap.add_argument("--quick", action="store_true", help="full pipeline only (no ablation runs)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    cam = Camera.load(a.camera)
    rip = Ripeness.load(a.ripeness) if a.ripeness.exists() else None
    variants = ["full"] if a.quick else ["full", "no_grabcut", "no_lens"]
    allres = {}
    for folder in a.folders:
        R = run_set(folder, cam, rip, variants)
        kind = "tomato" if "tomato" in folder.name else "date"
        F = R["full"]
        n_photos = len(list((folder / "truth").glob("*.json")))
        print(f"\n== {folder}  ({n_photos} photos, {F['true']} {kind}{'es' if kind == 'tomato' else 's'})")
        fails = F["ref_fail"]
        from collections import Counter
        print(f"  reference found in {n_photos - len(fails)}/{n_photos} photos" +
              (f"  (missed on: {', '.join(f'{t} x{c}' for t, c in sorted(Counter(fails).items()))})" if fails else ""))
        rows = F["rows"]
        print(f"  detection (photos with the reference found): recall {F['tp']}/{F['true_found']} "
              f"({100 * F['tp'] / max(1, F['true_found']):.1f}%), precision {F['tp']}/{F['pred']} "
              f"({100 * F['tp'] / max(1, F['pred']):.1f}%), mask IoU {np.mean(F['ious']):.3f}")
        print(f"  {'size (mm)':34s} {'L bias':>7s} {'L MAE':>6s} {'W MAE':>6s} {'L 95%':>6s} {'L rel':>6s} {'grade':>6s}")
        out = {}
        for name, v, kl, kw in (("ellipsoid fit (full)", "full", "fitL", "fitW"),
                                ("naive back-projection", "full", "naiveL", "naiveW"),
                                ("fit, without GrabCut", "no_grabcut", "fitL", "fitW"),
                                ("fit, without the lens model", "no_lens", "fitL", "fitW")):
            if v not in R or not R[v]["rows"]:
                continue
            rr = R[v]["rows"]
            eL, eW, rel = size_stats(rr, kl, kw)
            g = np.mean([grade(kind, r[kl]) == grade(kind, r["L"]) for r in rr])
            out[name] = {"L_bias": float(eL.mean()), "L_mae": float(np.abs(eL).mean()), "W_mae": float(np.abs(eW).mean()),
                         "L_p95": float(np.percentile(np.abs(eL), 95)), "L_rel": float(rel.mean()), "grade": float(g)}
            print(f"  {name:34s} {eL.mean():+7.2f} {np.abs(eL).mean():6.2f} {np.abs(eW).mean():6.2f} "
                  f"{np.percentile(np.abs(eL), 95):6.2f} {100 * rel.mean():5.1f}% {100 * g:5.1f}%")
        if rows:
            tilts = np.array([r["tilt"] for r in rows])
            for lo, hi in ((0, 15), (15, 25), (25, 36)):
                sel = [r for r, t in zip(rows, tilts) if lo <= t < hi]
                if sel:
                    eL, _, _ = size_stats(sel, "fitL", "fitW")
                    nL, _, _ = size_stats(sel, "naiveL", "naiveW")
                    print(f"    tilt {lo:2d}-{hi:2d} deg ({len(sel):3d} fruit): length MAE fit {np.abs(eL).mean():.2f} mm, "
                          f"naive {np.abs(nL).mean():.2f} mm (bias {nL.mean():+.2f})")
            if rip is not None:
                acc = np.mean([r["pred_stage"] == r["stage"] for r in rows])
                acc_nwb = np.mean([r["stage_no_wb"] == r["stage"] for r in rows])
                stages = sorted({r["stage"] for r in rows}, key=lambda s: list(rip.centroids[kind]).index(s)
                                if s in rip.centroids[kind] else 9)
                print(f"  ripeness: {100 * acc:.1f}% with white balance on the reference, {100 * acc_nwb:.1f}% without")
                print("    confusion (rows = true, columns = predicted): " + " ".join(f"{s[:9]:>9s}" for s in stages))
                for s in stages:
                    print(f"    {s:>44s}  " + " ".join(f"{sum(1 for r in rows if r['stage'] == s and r['pred_stage'] == p):9d}"
                                                     for p in stages))
                out["ripeness"] = {"acc": float(acc), "acc_no_wb": float(acc_nwb)}
        out["detection"] = {"recall": F["tp"] / max(1, F["true_found"]), "precision": F["tp"] / max(1, F["pred"]),
                            "iou": float(np.mean(F["ious"])) if F["ious"] else None, "ref_fail": fails}
        allres[str(folder)] = out
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
