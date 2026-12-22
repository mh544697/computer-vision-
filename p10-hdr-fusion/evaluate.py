#!/usr/bin/env python3
"""Score the HDR pipeline against the true scene radiance, with ablations.

  python evaluate.py data/test3 data/test5 data/ghost

Each folder: scenes from tools/make_scene.py (the bracket JPEGs, the true radiance, the true
camera response, the true hand-held shifts, the moving person's boxes).

Radiance error is in stops (|log2(estimate / truth)|) after one global scale (an HDR merge
knows radiance only up to a constant), by brightness band of the true scene: shadows (darkest
10%), mid-tones, highlights (brightest 10%); the sun disc, clipped in every shot, is left out.
Tone mapping: SSIM between the operator applied to the merged radiance and the same operator
applied to the true radiance (1 = the display shows exactly what the true scene would give).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from hdr import response as R
from hdr.align import align
from hdr.merge import merge
from hdr.tonemap import durand, fusion, luminance, reinhard


def true_g(meta):
    x, z = np.array(meta["crf_x"]), np.array(meta["crf_z"])
    return np.log(np.maximum(np.interp(np.arange(256), z, x), 1e-6))


def crf_rms(g, meta, zr=np.arange(20, 236)):
    d = g.mean(0)[zr] - true_g(meta)[zr]
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def errors(est, truth, moving=None):
    Lt, Le = luminance(truth), luminance(est)
    ok = (Lt < 1e5) & (Le > 0) & np.isfinite(Le)
    s = np.median(Lt[ok] / Le[ok])
    e = np.abs(np.log2(np.maximum(Le * s, 1e-12) / Lt))
    lo, hi = np.percentile(Lt[ok], 10), np.percentile(Lt[ok], 90)
    out = {"shadows": float(np.median(e[ok & (Lt < lo)])), "mid": float(np.median(e[ok & (Lt >= lo) & (Lt <= hi)])),
           "highlights": float(np.median(e[ok & (Lt > hi)])), "within_third": float((e[ok] < 1 / 3).mean())}
    if moving is not None and moving.any():
        out["moving_wrong"] = float((e[ok & moving] > 0.5).mean())
    return out


def grey_ssim(a, b):
    return float(ssim(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), data_range=255))


def clipped(img):
    return float(((img.max(2) >= 250) | (img.max(2) <= 4)).mean())


VARIANTS = {
    "full (parametric response, SNR weights)": dict(response="parametric", weights="snr", align=True),
    "hat weights": dict(response="parametric", weights="hat", align=True),
    "Debevec-Malik response": dict(response="debevec", weights="snr", align=True),
    "assumed gamma 2.2": dict(response="gamma", weights="snr", align=True),
    "no alignment": dict(response="parametric", weights="snr", align=False),
    "auto-selected response (CLI default)": dict(response="auto", weights="snr", align=True),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    allres = {}
    for folder in a.folders:
        metas = sorted(folder.glob("scene_*.json"))
        acc = {}
        shift_ok, shift_n = 0, 0
        tm = {"middle shot": [], "reinhard": [], "durand": [], "fusion": []}
        clip = {k: [] for k in tm}
        motion = False
        for mp in metas:
            meta = json.loads(mp.read_text())
            base = str(mp)[:-5]
            n = len(meta["exposure_times"])
            ims = [cv2.imread(f"{base}_{k}.jpg") for k in range(n)]
            truth = np.load(base + "_radiance.npy")
            times = meta["exposure_times"]
            ref = meta["reference"]
            mov = np.zeros(truth.shape[:2], bool)
            for x, y, w, h in meta["motion_boxes"]:
                mov[max(0, y):y + h, max(0, x):x + w] = True
            motion = motion or mov.any()
            aligned, sh = align(ims, ref)
            for (dx, dy), (tx, ty) in zip(sh, meta["shifts_px"]):
                shift_n += 1
                shift_ok += abs(dx + tx) <= 1 and abs(dy + ty) <= 1
            G = {"parametric": R.parametric(aligned, times), "debevec": R.debevec(aligned, times),
                 "gamma": R.gamma_response(2.2)}
            G["auto"], picked, _ = R.auto(aligned, times)
            acc.setdefault("_picks", []).append(picked)
            Gna = R.parametric(ims, times)
            variants = dict(VARIANTS)
            if motion:
                variants["full + deghosting"] = dict(response="parametric", weights="snr", align=True, deghost=True)
            full_rad = None
            for name, v in variants.items():
                imgs = aligned if v["align"] else ims
                g = G[v["response"]] if v["align"] else Gna
                rad, _ = merge(imgs, g, times, v["weights"], v.get("deghost", False), ref)
                e = errors(rad, truth, mov)
                e["crf_rms"] = crf_rms(g, meta)
                acc.setdefault(name, []).append(e)
                if name.startswith("full (") or name == "full + deghosting":
                    full_rad = rad
            # tone mapping fidelity of the last full variant (deghosted when there is motion)
            tR, tD = reinhard(truth), durand(truth)
            outs = {"middle shot": aligned[ref], "reinhard": reinhard(full_rad), "durand": durand(full_rad),
                    "fusion": fusion(aligned)}
            for k, img in outs.items():
                tm[k].append(grey_ssim(img, tD if k in ("durand", "fusion", "middle shot") else tR))
                clip[k].append(clipped(img))
        print(f"\n== {folder}  ({len(metas)} scenes, {len(json.loads(metas[0].read_text())['exposure_times'])} shots"
              f"{', with a moving person' if motion else ''})")
        print(f"  alignment: {shift_ok}/{shift_n} shots within 1 px of the true hand-held shift")
        cols = ["shadows", "mid", "highlights", "within_third", "crf_rms"] + (["moving_wrong"] if motion else [])
        print(f"  {'variant':42s} " + " ".join(f"{c:>12s}" for c in cols))
        res = {}
        picks = acc.pop("_picks")
        for name, rows in acc.items():
            m = {c: float(np.mean([r[c] for r in rows if c in r])) for c in cols}
            res[name] = m
            print(f"  {name:42s} " + " ".join(
                f"{100 * m[c]:11.1f}%" if c in ("within_third", "moving_wrong") else f"{m[c]:12.3f}" for c in cols))
        print("  (shadows/mid/highlights: median error in stops; crf_rms: response-curve error, ln units)")
        print(f"  auto-selection picked: {', '.join(f'{p} x{picks.count(p)}' for p in sorted(set(picks)))}")
        print("  display: SSIM to the same rendering of the true scene | clipped (black or white) pixels")
        for k in tm:
            ref_name = "Durand(truth)" if k != "reinhard" else "Reinhard(truth)"
            print(f"    {k:14s} SSIM {np.mean(tm[k]):.3f} vs {ref_name:16s} clipped {100 * np.mean(clip[k]):5.1f}%")
        res["display"] = {k: {"ssim": float(np.mean(tm[k])), "clipped": float(np.mean(clip[k]))} for k in tm}
        res["alignment_ok"] = shift_ok / max(1, shift_n)
        allres[str(folder)] = res
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
