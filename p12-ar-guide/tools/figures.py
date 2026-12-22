#!/usr/bin/env python3
"""README figures from out/eval (results.json, sweep.json, *_rows.json) and the annotated videos.

  python tools/figures.py --eval out/eval --videos out/tour1_ar.mp4 out/tour2_ar.mp4 --out docs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3, NEUTRAL = "#257de0", "#f47230", "#00b894", "#b3b3b3"      # categorical slots 1-3 in fixed order
TOURS = [("tour1", "tour 1"), ("tour2", "tour 2 (hard)"), ("tour3", "tour 3")]
BUILD = ["A minimal: ORB label, best PnP solution, hold", "B + ECC label refinement and tracking",
         "C + two-hypothesis disambiguation", "D + optical-flow carry-over = the guide"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def buildup(res, out):
    metrics = [("anchor_px_median", "card error, median (px)"), ("flip_events", "pose flips (events)"),
               ("coverage", "coverage (share of frames)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    x = np.arange(len(BUILD))
    w = 0.26
    for ax, (m, title) in zip(axes, metrics):
        for j, ((t, lab), col) in enumerate(zip(TOURS, (S1, S2, S3))):
            if t not in res:
                continue
            vals = [res[t]["variants"][b]["all"][m] for b in BUILD]
            ax.bar(x + (j - 1) * w, vals, w - 0.03, color=col, label=lab, edgecolor="white", linewidth=1)
        ax.set_xticks(x, ["A", "B", "C", "D"])
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        if m == "coverage":
            ax.set_ylim(0, 1)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    fig.text(0.01, 0.01, "A minimal (ORB label, best-fitting PnP pose, hold)   B + ECC on the label   "
             "C + two-hypothesis disambiguation   D + optical-flow carry-over (the guide)", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "buildup.png", dpi=130)
    plt.close(fig)


def detection(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, field, title, xl in ((axes[0], "recall_by_view_angle", "found, by viewing angle", "degrees off the marker's axis"),
                                 (axes[1], "recall_by_side_px", "found, by size on screen", "marker side (px)")):
        for j, (kd, lab, col) in enumerate((("aruco", "ArUco 100 mm", S1), ("image", "printed label 210 mm", S2))):
            bins = None
            hit = tot = None
            for t in ("tour1", "tour3"):                       # the two normal tours, pooled
                d = res[t]["detection"][kd][field]
                bins = list(d)
                h = np.array([(r or 0) * n for r, n in d.values()])
                n = np.array([n for _, n in d.values()])
                hit = h if hit is None else hit + h
                tot = n if tot is None else tot + n
            keep = tot >= 20
            xs = np.arange(len(bins))[keep]
            ax.bar(xs + (j - 0.5) * 0.38, (hit / np.maximum(tot, 1))[keep], 0.35, color=col, label=lab,
                   edgecolor="white", linewidth=1)
            ax.set_xticks(np.arange(len(bins)), bins)
            ax.set_xlim(-0.6, max(ax.get_xlim()[1] if j else 0, xs.max() + 0.6))
        ax.set_ylim(0, 1.05)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel(xl, color=TEXT2, fontsize=9)
        style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right", ncol=2)
    fig.text(0.01, 0.01, "Tours 1 and 3, frames with the anchor fully in view and unoccluded; bins with < 20 frames omitted.",
             color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out / "detection.png", dpi=130)
    plt.close(fig)


def smoothing(sweep, out):
    g = sweep["tour1"]["sweep"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pts = [(r["jitter_px_still_mean"], r["anchor_px_moving_median"], r) for r in g]
    ax.scatter([p[0] for p in pts if p[2]["min_cutoff"] is not None], [p[1] for p in pts if p[2]["min_cutoff"] is not None],
               s=36, color=NEUTRAL, edgecolor="white", linewidth=1, label="One-Euro settings (20)", zorder=2)
    marks = [(lambda r: r["min_cutoff"] is None, "no filter (the default)", S1, (10, -10)),
             (lambda r: r["min_cutoff"] == 3.0 and r["beta"] == 0.3, "light: 3 Hz, beta 0.3 (--smooth)", S3, (-6, 14)),
             (lambda r: r["min_cutoff"] == 1.0 and r["beta"] == 0.02, "textbook: 1 Hz, beta 0.02", S2, (8, 6))]
    for test, lab, col, off in marks:
        r = next(r for r in g if test(r))
        ax.scatter([r["jitter_px_still_mean"]], [r["anchor_px_moving_median"]], s=70, color=col, edgecolor="white",
                   linewidth=2, zorder=3)
        ax.annotate(lab, (r["jitter_px_still_mean"], r["anchor_px_moving_median"]), xytext=off,
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("jitter while the camera is still (px / frame)", color=TEXT2, fontsize=9)
    ax.set_ylabel("card error while panning, median (px)", color=TEXT2, fontsize=9)
    ax.set_title("Smoothing trades lag for steadiness (tour 1)", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "smoothing.png", dpi=130)
    plt.close(fig)


def timeline(ev, out, tour="tour2", key="aruco:7"):
    fig, ax = plt.subplots(figsize=(11, 3.3))
    rows = {}
    for tag in ("minimal", "guide"):
        p = ev / f"{tour}_{tag}_rows.json"
        if p.exists():
            rows[tag] = [r for r in json.loads(p.read_text()) if r["key"] == key and not r["occluded"]]
    if "guide" not in rows:
        plt.close(fig)
        return
    for r in rows["guide"]:                                       # in view, but not found by the detector
        if r.get("source") != "detected":
            f = r["frame"]
            ax.axvspan(f / 30 - 1 / 60, f / 30 + 1 / 60, color="#ececec", lw=0, zorder=0)
    for tag, lab, col in (("minimal", "A minimal: last pose held", S2), ("guide", "D the guide: carried by optical flow", S1)):
        rr = [r for r in rows.get(tag, []) if r["shown"]]
        if not rr:
            continue
        t = np.array([r["frame"] for r in rr]) / 30
        e = np.array([max(r["anchor"], 0.1) for r in rr])
        brk = np.where(np.diff(t) > 1.5 / 30)[0] + 1                 # gaps: card not shown
        for seg_t, seg_e in zip(np.split(t, brk), np.split(e, brk)):
            ax.plot(seg_t, seg_e, color=col, lw=2, label=lab)
            lab = None
    ax.set_yscale("log")
    ax.set_ylabel("card error (px, log)", color=TEXT2, fontsize=9)
    ax.set_xlabel("seconds (grey: marker in view but not detected; gaps in a line: no card shown)", color=TEXT2,
                  fontsize=9)
    ax.set_title(f"{key} on the hard tour: what happens in the detection dropouts", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=130)
    plt.close(fig)


def frames(videos, out, picks=((0, 0.12), (0, 0.42), (1, 0.30), (1, 0.66))):
    tiles = []
    for vi, frac in picks:
        if vi >= len(videos):
            continue
        cap = cv2.VideoCapture(str(videos[vi]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, f = cap.read()
        cap.release()
        if ok:
            tiles.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
    if len(tiles) >= 4:
        cv2.imwrite(str(out / "frames.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=Path("out/eval"))
    ap.add_argument("--videos", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = json.loads((a.eval / "results.json").read_text())
    buildup(res, a.out)
    detection(res, a.out)
    if (a.eval / "sweep.json").exists():
        smoothing(json.loads((a.eval / "sweep.json").read_text()), a.out)
    timeline(a.eval, a.out)
    if a.videos:
        frames(a.videos, a.out)
    print(f"figures -> {a.out}")


if __name__ == "__main__":
    main()
