"""Classification metrics without extra dependencies (numpy only)."""
from __future__ import annotations

import numpy as np


def confusion(y, pred, n):
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(pred)), 1)
    return cm


def summary(y, pred, n, prob=None):
    """accuracy, macro-F1 (over classes present in y), per-class recall/precision, confusion matrix."""
    y, pred = np.asarray(y), np.asarray(pred)
    cm = confusion(y, pred, n)
    present = cm.sum(1) > 0
    rec = np.where(present, np.diag(cm) / np.maximum(cm.sum(1), 1), np.nan)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = np.where(present, 2 * prec * rec / np.maximum(prec + rec, 1e-12), np.nan)
    out = {"accuracy": float((y == pred).mean()) if len(y) else float("nan"),
           "macro_f1": float(np.nanmean(f1)) if present.any() else float("nan"),
           "balanced_accuracy": float(np.nanmean(rec)) if present.any() else float("nan"),
           "recall": [None if np.isnan(v) else float(v) for v in rec],
           "precision": [float(v) for v in prec], "confusion": cm.tolist(), "n": int(len(y))}
    if prob is not None:
        prob = np.asarray(prob)
        top3 = np.argsort(-prob, axis=1)[:, :3]
        out["top3_accuracy"] = float(np.mean([yy in t for yy, t in zip(y, top3)]))
        out["nll"] = float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))))
        out["ece"] = ece(prob, y)
    return out


def ece(prob, y, bins=15):
    """Expected calibration error: |confidence - accuracy| averaged over confidence bins."""
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return float(e)
