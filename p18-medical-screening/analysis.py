#!/usr/bin/env python3
"""Look closely at the best model (chosen on validation AUROC): curves, calibration, explanations.

  python analysis.py --runs runs --cache data/cache --out docs

Writes docs/roc_pr.png (test ROC and precision-recall with the validation-chosen operating points),
docs/reliability.png (calibration before/after temperature scaling), docs/explain.png (occlusion
and Grad-CAM for a true positive, a false negative, a false positive and a true negative), and
runs/analysis.json (how much of the explanation falls on the image border: a shortcut check).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cxr.data import load_split  # noqa: E402
from cxr.engine import predict  # noqa: E402
from cxr.explain import border_share, gradcam, occlusion  # noqa: E402
from cxr.metrics import ece, fit_temperature, roc_curve  # noqa: E402
from cxr.models import Net  # noqa: E402

TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def best_run(runs):
    rows = {}
    for line in (runs / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["run_id"]] = r
    ft = [r for r in rows.values() if r.get("kind") == "finetune" and not r.get("diverged")
          and (runs / "checkpoints" / f"{r['run_id']}.pt").exists()]
    if not ft:
        raise SystemExit(f"no fine-tuned checkpoint in {runs}/checkpoints (run_experiments.py --save-checkpoints)")
    return max(ft, key=lambda r: r["val_auroc"])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    r = best_run(a.runs)
    ck = torch.load(a.runs / "checkpoints" / f"{r['run_id']}.pt", map_location="cpu", weights_only=True)
    net = Net(ck["backbone"], 2, pretrained=False)
    net.load_state_dict(ck["state"])
    net.eval()
    size = ck["input_size"]
    xv, yv, _ = load_split(a.cache, "val")
    xt, yt, mt = load_split(a.cache, "test")
    lv = predict(net, xv, size, device=a.device, logits_out=True)
    lt = predict(net, xt, size, device=a.device, logits_out=True)
    pt = softmax(lt)[:, 1]
    thr = {k.replace("at_", ""): v["threshold"] for k, v in r["test"].items() if k.startswith("at_")}

    # ROC and PR with the operating points chosen on validation
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(yt, pt)
    axes[0].plot(fpr, tpr, color=S1, lw=2)
    axes[0].plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    o = np.argsort(-pt)
    tp = np.cumsum(yt[o])
    prec, rec = tp / np.arange(1, len(o) + 1), tp / max(yt.sum(), 1)
    axes[1].plot(rec, prec, color=S1, lw=2)
    axes[1].axhline(yt.mean(), color=NEUTRAL, lw=1, ls="--")
    for (name, t), col in zip(thr.items(), (TEXT2, S2, S3)):
        m = r["test"][f"at_{name}"]
        axes[0].plot(1 - m["specificity"], m["sensitivity"], "o", color=col, ms=8, mec="white", mew=1.5,
                     label=f"threshold {name} ({t:.2f}): sens {m['sensitivity']:.2f}, spec {m['specificity']:.2f}")
        axes[1].plot(m["sensitivity"], m["precision"], "o", color=col, ms=8, mec="white", mew=1.5)
    axes[0].set_xlabel("1 - specificity (healthy children flagged)", color=TEXT2, fontsize=9)
    axes[0].set_ylabel("sensitivity (pneumonia found)", color=TEXT2, fontsize=9)
    axes[0].set_title(f"ROC on test, AUROC {r['test']['auroc']:.3f}", color=TEXT, fontsize=10, loc="left")
    axes[1].set_xlabel("recall (sensitivity)", color=TEXT2, fontsize=9)
    axes[1].set_ylabel("precision", color=TEXT2, fontsize=9)
    axes[1].set_title(f"Precision-recall on test, AP {r['test']['auprc']:.3f}", color=TEXT, fontsize=10, loc="left")
    for ax in axes:
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out / "roc_pr.png", dpi=130)
    plt.close(fig)

    # reliability before / after temperature scaling
    T = fit_temperature(lv, yv)
    pts = softmax(lt / T)[:, 1]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    edges = np.linspace(0, 1, 11)
    for p, lab, col in ((pt, f"as trained (ECE {ece(yt, pt):.3f})", S2), (pts, f"temperature {T:.2f} (ECE {ece(yt, pts):.3f})", S1)):
        mids, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p >= lo) & (p <= hi)
            if m.sum() >= 5:
                mids.append(p[m].mean())
                accs.append(yt[m].mean())
        ax.plot(mids, accs, "-o", color=col, lw=2, ms=5, label=lab)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1)
    ax.set_xlabel("predicted P(pneumonia)", color=TEXT2, fontsize=9)
    ax.set_ylabel("observed share with pneumonia", color=TEXT2, fontsize=9)
    ax.set_title("Calibration on test", color=TEXT, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out / "reliability.png", dpi=130)
    plt.close(fig)

    # explanations for one case of each kind (at the Youden threshold)
    t = thr.get("youden", 0.5)
    pred = (pt >= t).astype(int)
    picks = {}
    for name, cond, key in (("true positive", (yt == 1) & (pred == 1), -pt), ("false negative", (yt == 1) & (pred == 0), pt),
                            ("false positive", (yt == 0) & (pred == 1), -pt), ("true negative", (yt == 0) & (pred == 0), pt)):
        idx = np.where(cond)[0]
        if len(idx):
            picks[name] = int(idx[np.argsort(key[idx])[0]])
    fig, axes = plt.subplots(3, max(1, len(picks)), figsize=(3.2 * max(1, len(picks)), 9.6), squeeze=False)
    border = {}
    for c, (name, i) in enumerate(picks.items()):
        img = np.asarray(xt[i])
        occ, base = occlusion(net, img, size)
        cam = gradcam(net, img, size)
        border[name] = {"occlusion": border_share(occ), "gradcam": border_share(cam) if cam is not None else None}
        disp = np.asarray(torch.nn.functional.interpolate(torch.from_numpy(img.astype(np.float32))[None, None], size=(size, size),
                                                          mode="bilinear")[0, 0])
        axes[0, c].imshow(disp, cmap="gray")
        axes[0, c].set_title(f"{name}\nP(pneumonia) {base:.2f}", color=TEXT, fontsize=9)
        axes[1, c].imshow(disp, cmap="gray")
        lim = np.abs(occ).max() + 1e-9
        axes[1, c].imshow(occ, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.55)
        axes[1, c].set_title("occlusion: red = evidence for pneumonia", color=TEXT2, fontsize=8)
        axes[2, c].imshow(disp, cmap="gray")
        if cam is not None:
            axes[2, c].imshow(cam, cmap="magma", alpha=0.5)
        axes[2, c].set_title("Grad-CAM", color=TEXT2, fontsize=8)
        for rr in range(3):
            axes[rr, c].axis("off")
    fig.tight_layout()
    fig.savefig(a.out / "explain.png", dpi=110)
    plt.close(fig)

    # border share over many test images: is the evidence on the lungs or on the frame?
    rng = np.random.default_rng(0)
    sample = rng.choice(np.where(yt == 1)[0], min(40, int((yt == 1).sum())), replace=False)
    shares = [border_share(occlusion(net, np.asarray(xt[i]), size, batch=96)[0]) for i in sample]
    res = {"run_id": r["run_id"], "config": r["config"], "temperature": T, "ece_test": ece(yt, pt),
           "ece_test_scaled": ece(yt, pts), "examples": picks, "border_share_examples": border,
           "border_share_pneumonia_mean": float(np.mean(shares)), "border_area_share": float(1 - (1 - 2 * 0.12) ** 2)}
    (a.runs / "analysis.json").write_text(json.dumps(res, indent=1))
    print(f"best run {r['run_id']} ({r['config']['backbone']}, {r['config']['strategy']}, lr {r['config']['lr']:g}): "
          f"test AUROC {r['test']['auroc']:.3f}; ECE {res['ece_test']:.3f} -> {res['ece_test_scaled']:.3f} (T={T:.2f}); "
          f"occlusion evidence in the outer border: {100 * res['border_share_pneumonia_mean']:.0f} % "
          f"(the border is {100 * res['border_area_share']:.0f} % of the image)")
    print(f"-> {a.out}/roc_pr.png, reliability.png, explain.png; {a.runs}/analysis.json")


if __name__ == "__main__":
    main()
