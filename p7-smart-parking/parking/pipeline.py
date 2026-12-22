"""Frames in, per-bay features out; and the outputs (annotated video, log, chart, summary)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .lot import Lot
from .occupancy import BASE_FEATURES, REF_FEATURES, LinearModel, bay_features, lot_level
from .stabilize import Stabilizer

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---- input ------------------------------------------------------------------------
def frames(source):
    """Yield BGR frames from a video file or a folder of images (sorted by name)."""
    source = Path(source)
    if source.is_dir():
        for p in sorted(q for q in source.iterdir() if q.suffix.lower() in IMG_EXT):
            f = cv2.imread(str(p))
            if f is not None:
                yield f
        return
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {source}")
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def timing(source, start=None, interval=None):
    """(start hour, seconds between frames): CLI values, else the clip's sidecar JSON, else 0 h / 1 s."""
    side = Path(source).with_suffix(".json") if not Path(source).is_dir() else Path(source) / "clip.json"
    meta = json.loads(side.read_text()) if side.exists() else {}
    return (start if start is not None else meta.get("start_hour", 0.0),
            interval if interval is not None else meta.get("interval_s", 1.0))


def hhmm(h):
    h = h % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"


# ---- empty-lot reference -------------------------------------------------------------
DEFAULT_HEIGHTS = (0.0, 1.0)     # sample every bay on the ground and at roof height (metres)


def feature_names(heights, with_ref):
    names = BASE_FEATURES + (REF_FEATURES if with_ref else [])
    return [f"{n}@{z:g}m" for z in heights for n in names]


def heights_from_names(names):
    return tuple(sorted({float(n.split("@")[1][:-1]) for n in names if "@" in n})) or (0.0,)


def _all_patches(lot, frame, shift, heights):
    return [lot.patches(frame, shift, z) for z in heights]


def _features(pats_by_h, level, refs=None, ref_level=None):
    cols = []
    for h, pats in enumerate(pats_by_h):
        if refs is None:
            cols.append(np.stack([bay_features(p, level) for p in pats]))
        else:
            cols.append(np.stack([bay_features(p, level, r, ref_level) for p, r in zip(pats, refs[h])]))
    return np.concatenate(cols, 1)


def reference_patches(lot, empty, shift=(0.0, 0.0), judge=None, heights=(0.0,)):
    """Bay patches of the empty-lot photo (per height). Bays that are clearly NOT empty in it
    (overnight cars) get the median patch of the other bays in their row instead.

    judge: the trained reference-free model, if there is one; otherwise a bay counts as
    taken when its ground-level gradient spread is far above the other bays' (cars have
    strong, uneven edges; bare asphalt is uniformly fine-grained)."""
    pats = _all_patches(lot, empty, shift, heights)
    level = lot_level(lot.aisle_patches(empty, shift), pats[0])
    if judge is not None:
        F = _features(_all_patches(lot, empty, shift, heights_from_names(judge.features)), level)
        bad = judge.proba(F) > 0.5
    else:
        g = np.array([bay_features(p, level)[BASE_FEATURES.index("grad_std")] for p in pats[0]])
        med = np.median(g)
        mad = np.median(np.abs(g - med)) + 1e-3
        bad = g > med + 6 * mad
    rows = {}
    for k, b in enumerate(lot.bays):
        rows.setdefault(b.id.rstrip("0123456789") or "_", []).append(k)
    out = [list(p) for p in pats]
    for h in range(len(heights)):
        for ks in rows.values():
            good = [pats[h][k] for k in ks if not bad[k]] or [pats[h][k] for k in range(len(lot.bays)) if not bad[k]]
            if not good:
                continue
            sub = np.median(np.stack(good), axis=0).astype(np.uint8)
            for k in ks:
                if bad[k]:
                    out[h][k] = sub
    return out, level, [lot.bays[k].id for k in np.flatnonzero(bad)]


class FeatureExtractor:
    """Stabilise each frame against the frame the bays were drawn on, then features per bay,
    sampled on the ground and at roof height (calibrated lots) or on the image quad."""

    def __init__(self, lot: Lot, reference_frame=None, empty=None, stabilize=True, judge=None, heights=None):
        self.lot = lot
        calibrated = all(b.world is not None for b in lot.bays) and lot.camera is not None
        self.heights = tuple(heights) if heights is not None else (DEFAULT_HEIGHTS if calibrated else (0.0,))
        if not calibrated:
            self.heights = (0.0,)
        self.stab = Stabilizer(reference_frame) if (stabilize and reference_frame is not None) else None
        self.ref = self.ref_level = None
        self.ref_replaced = []
        if empty is not None:
            sh = self.stab.shift(empty) if self.stab else (0.0, 0.0)
            self.ref, self.ref_level, self.ref_replaced = reference_patches(lot, empty, sh, judge, self.heights)

    def __call__(self, frame):
        shift = self.stab.shift(frame) if self.stab else (0.0, 0.0)
        pats = _all_patches(self.lot, frame, shift, self.heights)
        level = lot_level(self.lot.aisle_patches(frame, shift), pats[0])
        return _features(pats, level, self.ref, self.ref_level), shift, level

    @property
    def names(self):
        return feature_names(self.heights, self.ref is not None)


# ---- models file ------------------------------------------------------------------------
def save_models(path, models: dict, thresholds: dict, meta: dict):
    d = {"thresholds": thresholds, "meta": meta}
    for k, m in models.items():
        d[k] = {"features": m.features, "mean": m.mean.tolist(), "scale": m.scale.tolist(),
                "coef": m.coef.tolist(), "intercept": float(m.intercept)}
    Path(path).write_text(json.dumps(d, indent=1))


def load_models(path):
    d = json.loads(Path(path).read_text())
    models = {k: LinearModel(v["features"], np.array(v["mean"]), np.array(v["scale"]), np.array(v["coef"]),
                             v["intercept"]) for k, v in d.items() if isinstance(v, dict) and "coef" in v}
    return models, d.get("thresholds", {}), d.get("meta", {})


# ---- output -------------------------------------------------------------------------------
def draw(frame, lot: Lot, state, shift, t_label, prob=None):
    out = frame.copy()
    over = frame.copy()
    for k, b in enumerate(lot.bays):
        o = (lot.outline(b) + np.float32(shift)).round().astype(np.int32)
        col = (40, 40, 230) if state[k] else (60, 200, 60)
        cv2.fillPoly(over, [o], col, cv2.LINE_AA)
        cv2.polylines(out, [o], True, col, 1, cv2.LINE_AA)
    cv2.addWeighted(over, 0.32, out, 0.68, 0, out)
    for k, b in enumerate(lot.bays):
        m = (lot.outline(b) + np.float32(shift)).mean(0)
        cv2.putText(out, b.id, (int(m[0]) - 9, int(m[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    n_occ = int(np.sum(state))
    n = len(lot.bays)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(out, f"{t_label}   FREE {n - n_occ} / {n}   occupied {100 * n_occ / n:.0f}%", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    w = 220
    x0 = out.shape[1] - w - 12
    cv2.rectangle(out, (x0, 10), (x0 + w, 24), (80, 80, 80), -1)
    cv2.rectangle(out, (x0, 10), (x0 + int(w * n_occ / n), 24), (40, 40, 230), -1)
    return out


def write_log(path, times, bay_ids, states):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "hour", "occupied", "free", "rate"] + bay_ids)
        for t, s in zip(times, states):
            w.writerow([hhmm(t), round(float(t), 4), int(s.sum()), int(len(s) - s.sum()),
                        round(float(s.mean()), 3)] + [int(v) for v in s])


def summarise(times, bay_ids, states, interval_s):
    S = np.asarray(states, bool)
    occ = S.sum(1)
    k = int(np.argmax(occ))
    visits = (np.diff(S.astype(int), axis=0) == 1).sum(0) + S[0]
    hours = S.sum(0) * interval_s / 3600
    return {"frames": int(len(S)), "from": hhmm(times[0]), "to": hhmm(times[-1]),
            "peak_occupied": int(occ[k]), "peak_time": hhmm(times[k]), "bays": len(bay_ids),
            "mean_rate": round(float(S.mean()), 3),
            "first_full": next((hhmm(t) for t, o in zip(times, occ) if o == len(bay_ids)), None),
            "per_bay": {b: {"occupied_hours": round(float(h), 2), "visits": int(v),
                            "mean_stay_h": round(float(h / v), 2) if v else None}
                        for b, h, v in zip(bay_ids, hours, visits)}}


def chart(path, times, bay_ids, states, truth=None, title="Occupancy"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = np.asarray(states, bool)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), height_ratios=[1, 1.3], sharex=True)
    a1.plot(times, 100 * S.mean(1), color="#c0392b", lw=1.8, label="detected")
    if truth is not None:
        a1.plot(times, 100 * np.asarray(truth).mean(1), color="#2c3e50", lw=1.0, ls="--", label="true")
        a1.legend(loc="upper right", frameon=False)
    a1.set_ylabel("occupied (%)")
    a1.set_ylim(0, 100)
    a1.set_title(title)
    a1.grid(alpha=0.3)
    a2.imshow(S.T, aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1.6,
              extent=[times[0], times[-1], len(bay_ids) - 0.5, -0.5])
    a2.set_yticks(range(len(bay_ids)))
    a2.set_yticklabels(bay_ids, fontsize=6)
    a2.set_ylabel("bay")
    ticks = np.arange(np.ceil(times[0]), np.floor(times[-1]) + 1)
    a2.set_xticks(ticks)
    a2.set_xticklabels([hhmm(t) for t in ticks])
    a2.set_xlabel("time of day")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
