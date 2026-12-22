#!/usr/bin/env python3
"""Merge an exposure bracket into an HDR image and tone-map it for display.

  python hdr_merge.py samples/street/street_0.jpg samples/street/street_1.jpg samples/street/street_2.jpg -o out/street
  python hdr_merge.py photos/ --times 0.001 0.004 0.016 --deghost -o out/market
  python hdr_merge.py data/memorial -o out/memorial          # folder with OpenCV's list.txt

Writes into -o:
  radiance.hdr          the merged scene radiance (linear, Radiance RGBE)
  reinhard.jpg          global tone mapping
  durand.jpg            local tone mapping (bilateral base/detail): most shadow and sky detail
  fusion.jpg            exposure fusion of the 8-bit shots (no HDR step), for comparison
  response.png          the camera response curve used to linearise, per channel (auto-selected)
  ghosts.jpg            (with --deghost) where each shot disagreed with the reference
  report.json           times, alignment shifts, dynamic range, clipped pixels per shot vs. result
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hdr import response as R
from hdr.align import align
from hdr.io import load_bracket, save_hdr
from hdr.merge import merge
from hdr.tonemap import durand, fusion, luminance, reinhard


def response_plot(path, g, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for c, col in zip(range(3), ("#2c6fbb", "#2e8b57", "#c0392b")):
        ax.plot(g[c], np.arange(256), color=col, lw=1.5)
    ax.set_xlabel("ln exposure (relative)")
    ax.set_ylabel("pixel value")
    ax.set_title(f"camera response ({label})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def clipped(img):
    return float(((img.max(2) >= 250) | (img.max(2) <= 4)).mean())


def run(images, times, response="parametric", weights="snr", deghost=False, do_align=True, gamma=2.2):
    ref = len(images) // 2
    shifts = [(0, 0)] * len(images)
    if do_align:
        images, shifts = align(images, ref)
    chosen, scores = response, None
    if response == "gamma":
        g = R.gamma_response(gamma)
    elif response == "debevec":
        g = R.debevec(images, times)
    elif response == "parametric":
        g = R.parametric(images, times)
    else:
        g, chosen, scores = R.auto(images, times)
    rad, dbg = merge(images, g, times, weights, deghost, ref)
    dbg.update({"response_used": chosen, "response_scores": scores})
    return rad, g, images, shifts, dbg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="photos of the bracket, or one folder")
    ap.add_argument("--times", type=float, nargs="+", help="exposure times in seconds, in the order given")
    ap.add_argument("--response", choices=["auto", "parametric", "debevec", "gamma"], default="auto",
                    help="auto: whichever curve makes the shots agree best (see hdr/response.py)")
    ap.add_argument("--gamma", type=float, default=2.2, help="for --response gamma")
    ap.add_argument("--weights", choices=["snr", "hat"], default="snr")
    ap.add_argument("--deghost", action="store_true", help="remove things that moved between the shots")
    ap.add_argument("--no-align", action="store_true", help="tripod: skip alignment")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/hdr"))
    a = ap.parse_args(argv)
    images, times, paths = load_bracket(a.inputs, a.times)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rad, g, aligned, shifts, dbg = run(images, times, a.response, a.weights, a.deghost, not a.no_align, a.gamma)
    save_hdr(a.out / "radiance.hdr", rad)
    outs = {"reinhard": reinhard(rad), "durand": durand(rad), "fusion": fusion(aligned)}
    for k, v in outs.items():
        cv2.imwrite(str(a.out / f"{k}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 92])
    response_plot(a.out / "response.png", g, dbg["response_used"])
    if dbg.get("ghost_masks") is not None:
        tiles = []
        for im, m in zip(aligned, dbg["ghost_masks"]):
            v = im.copy()
            v[m] = (0.5 * v[m] + [0, 0, 127]).astype(np.uint8)
            tiles.append(cv2.resize(v, None, fx=0.5, fy=0.5))
        cv2.imwrite(str(a.out / "ghosts.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    L = luminance(rad)
    dr = float(np.percentile(L, 99.9) / max(np.percentile(L, 0.1), 1e-12))
    rep = {"photos": [str(p) for p in paths], "exposure_times": times, "shifts_px": [list(map(int, s)) for s in shifts],
           "response": dbg["response_used"], "response_consistency": dbg["response_scores"], "dynamic_range": round(dr, 1), "stops": round(float(np.log2(dr)), 1),
           "clipped_share_per_shot": [round(clipped(im), 4) for im in images],
           "clipped_share_after": {k: round(clipped(v), 4) for k, v in outs.items()},
           "seconds": round(time.time() - t0, 2)}
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"{len(images)} shots, times {', '.join(f'{t:g}' for t in times)} s, shifts {rep['shifts_px']}, "
          f"response: {dbg['response_used']}")
    print(f"scene dynamic range {dr:,.0f}:1 ({rep['stops']} stops); clipped pixels: best single shot "
          f"{100 * min(rep['clipped_share_per_shot']):.1f}%, durand {100 * rep['clipped_share_after']['durand']:.1f}%")
    print(f"-> {a.out}/ (radiance.hdr, reinhard.jpg, durand.jpg, fusion.jpg, response.png, report.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
