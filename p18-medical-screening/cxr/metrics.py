"""Screening metrics (numpy only): threshold-free (AUROC, AUPRC) and at a chosen threshold.

In screening, accuracy hides what matters: with 62 % pneumonia in the test set, "always
pneumonia" scores 62 %. So every model is reported with sensitivity (pneumonia found),
specificity (healthy children not flagged), precision (PPV), NPV, F1 and the confusion matrix,
at a threshold chosen on validation, never on test:
  0.5         the default
  youden      max(sensitivity + specificity - 1)
  sens95      the highest threshold that keeps validation sensitivity >= 95 % (a screening choice:
              missing pneumonia costs more than a second look at a healthy child)
"""
from __future__ import annotations

import numpy as np


def roc_auc(y, s):
    """Rank-based AUROC (Mann-Whitney), ties counted half."""
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    r = np.arange(1, len(order) + 1, dtype=float)
    while i < len(order):                                   # average ranks of ties
        j = i
        while j + 1 < len(order) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def average_precision(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def roc_curve(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    thr = np.unique(s)[::-1]
    P, N = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    tpr = [((s >= t) & (y == 1)).sum() / P for t in thr]
    fpr = [((s >= t) & (y == 0)).sum() / N for t in thr]
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1], np.r_[np.inf, thr, -np.inf]


def at_threshold(y, s, t):
    y, s = np.asarray(y), np.asarray(s, float)
    p = (s >= t).astype(int)
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ppv, npv = tp / max(tp + fp, 1), tn / max(tn + fn, 1)
    return {"threshold": float(t), "accuracy": (tp + tn) / max(len(y), 1), "sensitivity": sens, "specificity": spec,
            "precision": ppv, "npv": npv, "f1": 2 * ppv * sens / max(ppv + sens, 1e-12),
            "balanced_accuracy": (sens + spec) / 2, "confusion": [[tn, fp], [fn, tp]]}


def choose_threshold(y, s, rule):
    if rule == "0.5":
        return 0.5
    fpr, tpr, thr = roc_curve(y, s)
    if rule == "youden":
        k = int(np.argmax(tpr - fpr))
        return float(np.clip(thr[k], 0, 1))
    if rule == "sens95":
        ok = np.where(tpr >= 0.95)[0]
        return float(np.clip(thr[ok[0]], 0, 1)) if len(ok) else 0.0
    raise ValueError(rule)


def summary(y, s, thresholds=None):
    """Threshold-free metrics + metrics at each named threshold ({name: value})."""
    out = {"auroc": roc_auc(y, s), "auprc": average_precision(y, s), "n": int(len(y)),
           "prevalence": float(np.mean(y)) if len(y) else float("nan")}
    for name, t in (thresholds or {"0.5": 0.5}).items():
        out[f"at_{name}"] = at_threshold(y, s, t)
    return out


def ece(y, s, bins=10):
    """Expected calibration error of the pneumonia probability."""
    y, s = np.asarray(y), np.asarray(s, float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s > lo) & (s <= hi) if lo > 0 else (s >= lo) & (s <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(e)


def fit_temperature(logits, y, grid=np.exp(np.linspace(np.log(0.25), np.log(8), 200))):
    """Temperature T minimising validation NLL of softmax(logits / T) (a 1-D search, no gradients needed)."""
    logits = np.asarray(logits, float)
    best, bt = np.inf, 1.0
    for T in grid:
        z = logits / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -lp[np.arange(len(y)), y].mean()
        if nll < best:
            best, bt = nll, float(T)
    return bt
