#!/usr/bin/env python3
"""README figures.

  python tools/figures.py --camera out/camera.json --sets data/tomato_top data/tomato_oblique --out docs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import match, truth_masks  # noqa: E402
from produce.geometry import Camera  # noqa: E402
from produce.ripeness import Ripeness  # noqa: E402
from produce.sizer import measure_photo  # noqa: E402


def side_view(path):
    """Why back-projecting the outline onto the table overestimates a round fruit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    C = np.array([-120.0, 380.0])                         # camera (x, height) mm, tilted view
    cx, r, c = 60.0, 35.0, 29.0                           # tomato: half-width 35, half-height 29
    t = np.linspace(0, 2 * np.pi, 400)
    ell = np.c_[cx + r * np.cos(t), c + c * np.sin(t)]
    ax.fill(ell[:, 0], ell[:, 1], color="#e74c3c", alpha=0.85, zorder=3)
    # tangent rays: extreme angles from the camera to the ellipse
    ang = np.arctan2(ell[:, 1] - C[1], ell[:, 0] - C[0])
    for p in (ell[np.argmin(ang)], ell[np.argmax(ang)]):
        d = p - C
        s = -C[1] / d[1]
        g = C + s * d
        ax.plot([C[0], g[0]], [C[1], g[1]], color="#7f8c8d", lw=1, zorder=2)
        ax.plot(g[0], 0, "o", color="#2c3e50", ms=4, zorder=4)
    xs = sorted(C[0] - C[1] / (p[1] - C[1]) * (p[0] - C[0]) for p in (ell[np.argmin(ang)], ell[np.argmax(ang)]))
    ax.annotate("", xy=(xs[1], -14), xytext=(xs[0], -14), arrowprops=dict(arrowstyle="<->", color="#2c3e50"))
    ax.text(np.mean(xs), -30, f"naive (outline on the table): {xs[1] - xs[0]:.0f} mm", ha="center", color="#2c3e50")
    ax.annotate("", xy=(cx + r, 2 * c + 12), xytext=(cx - r, 2 * c + 12), arrowprops=dict(arrowstyle="<->", color="#c0392b"))
    ax.text(cx, 2 * c + 18, f"true width {2 * r:.0f} mm", ha="center", color="#c0392b")
    ax.axhline(0, color="#95a5a6", lw=2)
    ax.plot(*C, "ks", ms=8)
    ax.text(C[0] + 8, C[1] - 6, "phone", va="top")
    ax.set_xlim(-140, 200)
    ax.set_ylim(-45, 400)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A round fruit seen at an angle: its outline lands on the table too wide")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", type=Path, required=True)
    ap.add_argument("--ripeness", type=Path, default=Path("models/ripeness.json"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    side_view(a.out / "why_naive_fails.png")
    cam = Camera.load(a.camera)
    rip = Ripeness.load(a.ripeness)
    rows = []
    example = None
    for folder in a.sets:
        for tp in sorted((folder / "truth").glob("*.json")):
            tr = json.loads(tp.read_text())
            img = cv2.imread(str(folder / "photos" / (tp.stem + ".jpg")))
            try:
                res = measure_photo(img, cam, tr["kind"], rip)
            except RuntimeError:
                continue
            ign = {i for i, it in enumerate(tr["items"]) if it.get("cut_by_frame")}
            for f, i, _ in match(res, truth_masks(tr, img.shape[:2]), ign)[0]:
                rows.append((tr["tilt_deg"], f.length_mm - tr["items"][i]["length_mm"],
                             f.naive_length_mm - tr["items"][i]["length_mm"]))
            if example is None and tr["tilt_deg"] > 25 and len(res.fruits) >= 6:
                example = (img, res, tr)
    # error vs tilt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(R[:, 0], R[:, 2], s=8, color="#7f8c8d", alpha=0.6, label="naive back-projection")
    ax.scatter(R[:, 0], R[:, 1], s=8, color="#c0392b", alpha=0.7, label="ellipsoid fit")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("phone tilt from vertical (degrees)")
    ax.set_ylabel("length error (mm)")
    ax.set_title(f"Tomato length error vs. tilt ({len(R)} tomatoes)")
    ax.set_ylim(-15, 45)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out / "error_vs_tilt.png", dpi=110)
    plt.close(fig)
    # pipeline on one oblique photo
    if example is not None:
        from size_produce import annotate
        img, res, tr = example
        lab = res.labels
        col = np.random.default_rng(2).integers(60, 255, (lab.max() + 1, 3)).astype(np.uint8)
        col[0] = 0
        seg = col[lab]
        ann = annotate(img, res, tr["kind"])

        def lbl(im, s):
            im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (640, 26), (20, 20, 20), -1)
            cv2.putText(im, s, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return im
        cv2.imwrite(str(a.out / "pipeline.jpg"), np.hstack([lbl(img, f"photo, phone tilted {tr['tilt_deg']:.0f} deg"),
                                                            lbl(seg, "fruit found and separated"),
                                                            lbl(ann, "fitted ellipsoid outline (green), size, grade, ripeness")]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"figures -> {a.out}/")


if __name__ == "__main__":
    main()
