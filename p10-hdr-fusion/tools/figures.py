#!/usr/bin/env python3
"""README figures from a synthetic ghost scene (and the real Memorial Church bracket, if downloaded).

  python tools/figures.py --scene data/ghost/scene_003 --memorial data/memorial --out docs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdr import response as R  # noqa: E402
from hdr.align import align  # noqa: E402
from hdr.io import load_bracket  # noqa: E402
from hdr.merge import merge  # noqa: E402
from hdr.tonemap import durand, fusion, reinhard  # noqa: E402


def lbl(im, s, w=400):
    h = int(im.shape[0] * w / im.shape[1])
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (w, 22), (20, 20, 20), -1)
    cv2.putText(im, s, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True, help="path prefix, e.g. data/ghost/scene_003")
    ap.add_argument("--memorial", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(str(a.scene) + ".json").read_text())
    n = len(meta["exposure_times"])
    ims = [cv2.imread(f"{a.scene}_{k}.jpg") for k in range(n)]
    times = meta["exposure_times"]
    al, _ = align(ims, n // 2)
    g = R.parametric(al, times)
    rad0, _ = merge(al, g, times, deghost=False)
    rad1, dbg = merge(al, g, times, deghost=True)
    truth = np.load(str(a.scene) + "_radiance.npy")
    row1 = [lbl(im, f"shot {k + 1}: {meta['ev'][k]:+d} EV") for k, im in enumerate(ims)]
    gm = al[0].copy()
    for k, m in enumerate(dbg["ghost_masks"]):
        if k != n // 2:
            gm[m] = (0.4 * gm[m] + [0, 0, 150]).astype(np.uint8)
    row2 = [lbl(durand(rad0), "merged, no deghosting: ghosts"), lbl(durand(rad1), "merged + deghosting (Durand)"),
            lbl(durand(truth), "true scene, same tone mapping")]
    row3 = [lbl(reinhard(rad1), "Reinhard (global)"), lbl(fusion(al), "exposure fusion (no HDR)"),
            lbl(gm, "pixels rejected as moving (red)")]
    cv2.imwrite(str(a.out / "bracket_to_hdr.jpg"), np.vstack([np.hstack(r) for r in (row1, row2, row3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    # response curves vs truth
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zt = np.log(np.maximum(np.interp(np.arange(256), meta["crf_z"], meta["crf_x"]), 1e-6))
    zt -= zt[128]
    fig, axs = plt.subplots(1, 2 if a.memorial else 1, figsize=(10 if a.memorial else 5.2, 3.6), squeeze=False)
    ax = axs[0, 0]
    ax.plot(zt, np.arange(256), "k", lw=3, alpha=0.35, label="true")
    for name, gg, st in (("parametric fit", R.parametric(al, times), "-"), ("Debevec-Malik", R.debevec(al, times), "--"),
                         ("assumed gamma 2.2", R.gamma_response(2.2), ":")):
        c = gg.mean(0) - gg.mean(0)[128]
        ax.plot(c, np.arange(256), st, lw=1.4, label=name)
    ax.set_xlim(-8, 2)
    ax.set_xlabel("ln exposure (relative)")
    ax.set_ylabel("pixel value")
    ax.set_title("camera response: synthetic scene with a moving person")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    if a.memorial:
        mi, mt, _ = load_bracket([a.memorial])
        gm_ = R.parametric(mi, mt)
        gd = R.debevec(mi, mt)
        ax = axs[0, 1]
        for c, col in zip(range(3), ("#2c6fbb", "#2e8b57", "#c0392b")):
            ax.plot(gm_[c], np.arange(256), color=col, lw=1.5)
            ax.plot(gd[c] - gd[c][128], np.arange(256), "--", color=col, lw=1, alpha=0.7)
        ax.set_xlabel("ln exposure (relative)")
        ax.set_title("real bracket (Memorial Church, 16 shots): parametric (solid) vs Debevec (dashed)", fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out / "response.png", dpi=110)
    plt.close(fig)
    print(f"figures -> {a.out}/")


if __name__ == "__main__":
    main()
