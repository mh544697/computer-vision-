#!/usr/bin/env python3
"""Measure the AR guide against the tours' ground truth (true camera pose for every frame).

  python evaluate.py data/tour1 data/tour2 data/tour3 --calib out/camera.json --out out/eval
  python evaluate.py data/tour1 --calib out/camera.json --sweep        # One-Euro parameter sweep

1. Detection, per anchor type (ArUco marker vs printed label found by ORB + homography):
   share of frames found while fully in view and unoccluded, by viewing angle and by size on
   screen; corner accuracy; wrong detections; milliseconds per frame.
2. Pose and overlay, per tracker variant (same detections for all, so only the tracker differs):
   - overlay error: where the card's corners are drawn vs where they should be (px), split into
     frames where the camera is still and where it pans;
   - jitter: frame-to-frame card movement that the camera did not make (px), still frames;
   - flips: frames whose estimated marker rotation is > 30 deg off (the IPPE ambiguity);
   - rotation error (deg) and distance error (%) of the marker pose;
   - coverage: share of in-view frames with a card shown (incl. held through short dropouts).
Variants, cumulative: A minimal (label by ORB alone, best-fitting PnP solution, last pose held
through dropouts); B + ECC refinement/tracking of the label; C + two-hypothesis disambiguation;
D + optical-flow carry-over through dropouts (= the guide). Then one change at a time from the
guide: One-Euro filter (light, textbook); iterative PnP; no sub-pixel corners; no calibration
(typical field of view assumed); the true camera (oracle).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ar.camera import Camera, rotation_angle_deg
from ar.flow import FlowPropagator, frame_homography
from ar.markers import ArucoFinder, MarkerSet, rect_object, square_object
from ar.pose import LIGHT, TEXTBOOK, Tracker
from ar.render import Renderer

ANGLE_BINS = [(0, 30), (30, 45), (45, 60), (60, 90)]
SIZE_BINS = [(0, 30), (30, 60), (60, 120), (120, 10000)]
STILL_PX, MOVING_PX = 3.0, 15.0          # true card motion per frame
FLIP_DEG = 30.0


def kind(key):
    return "aruco" if key.startswith("aruco:") else "image"


def obj_points(key, exhibits):
    v = exhibits[key]
    return square_object(v["size_mm"]) if kind(key) == "aruco" else rect_object(v["width_mm"], v["height_mm"])


class Truth:
    def __init__(self, d):
        t = json.loads((d / "tour.json").read_text())
        self.fps, self.n, self.vis = t["fps"], t["frames"], t["visibility"]
        self.cam = Camera.load(d / "camera_true.json")
        self.Rc = [cv2.Rodrigues(np.array(p["rvec"], float))[0] for p in t["camera_poses"]]
        self.tc = [np.array(p["tvec"], float) for p in t["camera_poses"]]
        self.markers = {k: (np.array(v["R"], float), np.array(v["t"], float)) for k, v in t["markers"].items()}

    def pose(self, i, key):
        """Marker -> camera rotation matrix and translation (mm)."""
        Rm, cm = self.markers[key]
        return self.Rc[i] @ Rm, self.Rc[i] @ cm + self.tc[i]

    def visible(self, i, key):
        v = self.vis[i][key]
        return v["in_view"] and not v["occluded"]


def detect_all(d, exhibits):
    """Detections for every frame (with and without sub-pixel ArUco corners) and timings."""
    ms = MarkerSet(exhibits, d, subpix=True)
    plain = MarkerSet({k: v for k, v in exhibits.items() if kind(k) == "image"}, d, refine=False, track=False)
    raw_aruco = ArucoFinder({int(k.split(":")[1]): v["size_mm"] for k, v in exhibits.items() if kind(k) == "aruco"},
                            subpix=False)
    cap = cv2.VideoCapture(str(d / "tour.mp4"))
    dets, dets_nosub, dets_plain, dets_flow, dets_nosub_flow, frames_kept = [], [], [], [], [], {}
    prop, prop_nosub = FlowPropagator(), FlowPropagator()
    t_ar, t_img, t_flow, prev = [], [], [], None
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        a = ms.aruco(g)
        t1 = time.perf_counter()
        im = []
        if ms.images:
            feats = ms.frame_orb.detectAndCompute(g, None)
            for finder in ms.images:
                im += finder(g, feats)
        t2 = time.perf_counter()
        t_ar.append(t1 - t0)
        t_img.append(t2 - t1)
        dets.append(a + im)
        dets_nosub.append(raw_aruco(g) + im)
        if plain.images:
            pf = [f(g, feats) for f in plain.images]
            dets_plain.append(a + [x for lst in pf for x in lst])
        else:
            dets_plain.append(a)
        t3 = time.perf_counter()
        H = frame_homography(prev, g)
        t_flow.append(time.perf_counter() - t3)
        dets_flow.append(prop(g, dets[-1], H))
        dets_nosub_flow.append(prop_nosub(g, dets_nosub[-1], H))
        prev = g
        if i % 10 == 0:
            frames_kept[i] = f
        i += 1
    cap.release()
    sets = {"plain": dets_plain, "ecc": dets, "flow": dets_flow, "nosub_flow": dets_nosub_flow}
    return sets, frames_kept, {"aruco_ms": 1000 * float(np.mean(t_ar)), "image_marker_ms": 1000 * float(np.mean(t_img)),
                               "flow_ms": 1000 * float(np.mean(t_flow))}


def detection_stats(truth, dets, exhibits):
    out = {}
    for kd in ("aruco", "image"):
        keys = [k for k in exhibits if kind(k) == kd]
        if not keys:
            continue
        by_angle = {f"{a}-{b}": [0, 0] for a, b in ANGLE_BINS}
        by_size = {f"{a}-{b}" if b < 10000 else f"{a}+": [0, 0] for a, b in SIZE_BINS}
        found = total = wrong = tracked = 0
        corner_err, corner_err_tr, occl_found, occl_total = [], [], 0, 0
        for i in range(truth.n):
            got = {d.key: d for d in dets[i]}
            for k in keys:
                v = truth.vis[i][k]
                if k in got:
                    R, t = truth.pose(i, k)
                    q = truth.cam.project(obj_points(k, exhibits), cv2.Rodrigues(R)[0], t)
                    e = float(np.mean(np.linalg.norm(q - got[k].corners, axis=1)))
                    side = max(v["side_px"], 1.0)
                    if e > max(15.0, 0.1 * side):              # off by more than 10 % of its size
                        wrong += 1
                    elif v["in_view"]:
                        (corner_err_tr if got[k].tracked else corner_err).append(e)
                if v["in_view"] and v["occluded"]:
                    occl_total += 1
                    occl_found += k in got
                if not truth.visible(i, k):
                    continue
                total += 1
                hit = k in got
                found += hit
                tracked += hit and got[k].tracked
                for (a, b) in ANGLE_BINS:
                    if a <= v["view_angle_deg"] < b:
                        by_angle[f"{a}-{b}"][0] += hit
                        by_angle[f"{a}-{b}"][1] += 1
                for (a, b) in SIZE_BINS:
                    if a <= v["side_px"] < b:
                        lab = f"{a}-{b}" if b < 10000 else f"{a}+"
                        by_size[lab][0] += hit
                        by_size[lab][1] += 1
        out[kd] = {"recall": found / max(total, 1), "recall_without_tracking": (found - tracked) / max(total, 1),
                   "frames": total, "wrong_detections": wrong,
                   "corner_err_px_median_tracked": float(np.median(corner_err_tr)) if corner_err_tr else None,
                   "corner_err_px_median": float(np.median(corner_err)) if corner_err else None,
                   "corner_err_px_p95": float(np.percentile(corner_err, 95)) if corner_err else None,
                   "partly_occluded_found": f"{occl_found}/{occl_total}",
                   "recall_by_view_angle": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in by_angle.items()},
                   "recall_by_side_px": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in by_size.items()}}
    return out


def run_tracker(truth, dets, exhibits, cam, renderer_true, **opts):
    """Per-frame overlay/pose errors for one tracker configuration."""
    tracker = Tracker(cam, fps=truth.fps, **opts)
    is_tracked = lambda i, k: any(x.key == k and x.tracked for x in dets[i])      # noqa: E731
    rend = Renderer(cam, exhibits)
    rows = []                 # (frame, key, shown_age, anchor_err, rot_err, dist_err_rel, still/moving, jitter)
    prev = {}
    for i in range(truth.n):
        tracks = tracker.update(dets[i])
        for k in exhibits:
            v = truth.vis[i][k]
            R, t = truth.pose(i, k)
            obj = obj_points(k, exhibits)
            c3, _ = renderer_true.card_corners_3d(k, obj)
            q_true = truth.cam.project(c3, cv2.Rodrigues(R)[0], t)
            tr = tracks.get(k)
            q_est = rend.cam.project(rend.card_corners_3d(k, obj)[0], tr.rvec, tr.tvec) if tr is not None else None
            motion = None
            if k in prev and prev[k][0] == i - 1:
                motion = float(np.mean(np.linalg.norm(q_true - prev[k][1], axis=1)))
            jit = None
            if q_est is not None and k in prev and prev[k][0] == i - 1 and prev[k][2] is not None \
                    and tr.age == 0 and prev[k][3] == 0:
                jit = float(np.mean(np.linalg.norm((q_est - prev[k][2]) - (q_true - prev[k][1]), axis=1)))
            prev[k] = (i, q_true, q_est, tr.age if tr is not None else None)
            if not v["in_view"]:
                continue
            row = {"frame": i, "key": k, "occluded": v["occluded"], "shown": tr is not None, "motion": motion,
                   "jitter": jit, "angle": v["view_angle_deg"], "side": v["side_px"]}
            if tr is not None:
                Re = cv2.Rodrigues(tr.rvec)[0]
                row.update(anchor=float(np.mean(np.linalg.norm(q_est - q_true, axis=1))),
                           rot=rotation_angle_deg(R, Re), dist=float(abs(np.linalg.norm(tr.tvec) / np.linalg.norm(t) - 1)),
                           age=tr.age, source="held" if tr.age else ("tracked" if is_tracked(i, k) else "detected"))
            rows.append(row)
    return rows


def summarise(rows, kd=None):
    rows = [r for r in rows if kd is None or kind(r["key"]) == kd]
    vis = [r for r in rows if not r["occluded"]]
    shown = [r for r in rows if r["shown"]]
    if not rows:
        return None
    anc = np.array([r["anchor"] for r in shown]) if shown else np.array([np.nan])
    still = [r["anchor"] for r in shown if r["motion"] is not None and r["motion"] < STILL_PX]
    moving = [r["anchor"] for r in shown if r["motion"] is not None and r["motion"] > MOVING_PX]
    jit = [r["jitter"] for r in shown if r["jitter"] is not None and r["motion"] is not None and r["motion"] < STILL_PX]
    rot = np.array([r["rot"] for r in shown]) if shown else np.array([np.nan])
    flips = int(np.sum(rot > FLIP_DEG))
    # flip events: entering the flipped state
    ev, last = 0, {}
    for r in shown:
        f = r["rot"] > FLIP_DEG
        if f and not last.get(r["key"], (False, -9))[0]:
            ev += 1
        last[r["key"]] = (f, r["frame"])
    med = lambda x: float(np.median(x)) if len(x) else None      # noqa: E731
    return {"coverage": sum(r["shown"] for r in vis) / max(len(vis), 1),
            "held_through_occlusion": sum(r["shown"] for r in rows if r["occluded"]) / max(sum(r["occluded"] for r in rows), 1),
            "anchor_px_median": med(anc), "anchor_px_mean": float(np.mean(anc)), "anchor_px_p95": float(np.percentile(anc, 95)),
            "anchor_px_still_median": med(still), "anchor_px_moving_median": med(moving),
            "jitter_px_still_mean": float(np.mean(jit)) if jit else None,
            "rot_err_deg_median": med(rot), "dist_err_pct_median": 100 * med([r["dist"] for r in shown]) if shown else None,
            "flip_frames": flips, "flip_events": ev, "frames_shown": len(shown),
            "anchor_px_median_by_source": {src: med([r["anchor"] for r in shown if r["source"] == src])
                                           for src in ("detected", "tracked", "held")},
            "share_by_source": {src: sum(r["source"] == src for r in shown) / max(len(shown), 1)
                                for src in ("detected", "tracked", "held")}}


def variants(cam_cal, cam_true, size):
    """(name, detection set, camera, tracker options): a cumulative build-up, then one change at a time."""
    g = dict(smooth=False, disambiguate=True)
    return [("A minimal: ORB label, best PnP solution, hold", "plain", cam_cal, dict(smooth=False, disambiguate=False)),
            ("B + ECC label refinement and tracking", "ecc", cam_cal, dict(smooth=False, disambiguate=False)),
            ("C + two-hypothesis disambiguation", "ecc", cam_cal, g),
            ("D + optical-flow carry-over = the guide", "flow", cam_cal, g),
            ("guide + light One-Euro (--smooth)", "flow", cam_cal, dict(g, smooth=True, **LIGHT)),
            ("guide + textbook One-Euro (1 Hz, beta 0.02)", "flow", cam_cal, dict(g, smooth=True, **TEXTBOOK)),
            ("guide, iterative PnP (1 solution)", "flow", cam_cal, dict(g, method="iterative")),
            ("guide, no sub-pixel corners", "nosub_flow", cam_cal, g),
            ("guide, no calibration (f = 0.78 w)", "flow", Camera.guess(*size), g),
            ("guide, true camera (oracle)", "flow", cam_true, g)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tours", type=Path, nargs="+")
    ap.add_argument("--calib", type=Path, default=Path("out/camera.json"))
    ap.add_argument("--out", type=Path, default=Path("out/eval"))
    ap.add_argument("--sweep", action="store_true", help="One-Euro parameter grid instead of the variants")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for d in a.tours:
        truth = Truth(d)
        exhibits = json.loads((d / "exhibits.json").read_text())
        if a.calib.exists():
            cam_cal = Camera.load(a.calib)
        else:
            print(f"  WARNING: {a.calib} not found, using the true camera as 'calibrated'")
            cam_cal = truth.cam
        t0 = time.perf_counter()
        sets, kept, speed = detect_all(d, exhibits)
        dets = sets["flow"]
        print(f"{d.name}: {truth.n} frames, detection {time.perf_counter() - t0:.0f} s "
              f"(ArUco {speed['aruco_ms']:.1f} ms/frame, image marker {speed['image_marker_ms']:.1f} ms/frame, "
              f"flow {speed['flow_ms']:.1f} ms/frame)")
        rend_true = Renderer(truth.cam, exhibits)
        res = {"frames": truth.n, "speed": speed}
        if a.sweep:
            grid = []
            s = summarise(run_tracker(truth, dets, exhibits, cam_cal, rend_true, smooth=False, disambiguate=True))
            grid.append({"min_cutoff": None, "beta": None, "beta_rot": None, **s})
            print(f"  no filter: anchor median {s['anchor_px_median']:.2f} still {s['anchor_px_still_median']:.2f} "
                  f"moving {s['anchor_px_moving_median']:.2f} jitter {s['jitter_px_still_mean']:.3f}")
            # beta_rot moves with beta (rotation speeds ~1/100 of translation speeds in mm/s)
            for mc, b in itertools.product([0.3, 1.0, 3.0, 10.0], [0.005, 0.02, 0.08, 0.3, 1.0]):
                br = 100 * b
                s = summarise(run_tracker(truth, dets, exhibits, cam_cal, rend_true, smooth=True, disambiguate=True,
                                          min_cutoff=mc, beta=b, beta_rot=br))
                grid.append({"min_cutoff": mc, "beta": b, "beta_rot": br, **s})
                print(f"  mc {mc:4.1f} beta {b:5.3f} beta_rot {br:4.1f}: anchor median {s['anchor_px_median']:.2f} "
                      f"still {s['anchor_px_still_median']:.2f} moving {s['anchor_px_moving_median']:.2f} "
                      f"jitter {s['jitter_px_still_mean']:.3f}")
            res["sweep"] = grid
        else:
            res["detection"] = detection_stats(truth, sets["ecc"], exhibits)
            res["detection_image_orb_only"] = detection_stats(truth, sets["plain"], exhibits).get("image")
            res["variants"] = {}
            # time the tracker + renderer on the kept frames
            g = Tracker(cam_cal, fps=truth.fps)
            r = Renderer(cam_cal, exhibits)
            tt, tr_ = [], []
            for i, f in kept.items():
                t0 = time.perf_counter()
                tracks = g.update(dets[i])
                t1 = time.perf_counter()
                r.draw(f, tracks, dets[i])
                tt.append(t1 - t0)
                tr_.append(time.perf_counter() - t1)
            speed.update(tracker_ms=1000 * float(np.mean(tt)), render_ms=1000 * float(np.mean(tr_)))
            for name, which, cam, opts in variants(cam_cal, truth.cam, truth.cam.size):
                rows = run_tracker(truth, sets[which], exhibits, cam, rend_true, **opts)
                res["variants"][name] = {"all": summarise(rows), "aruco": summarise(rows, "aruco"),
                                         "image": summarise(rows, "image")}
                tag = ("minimal" if name.startswith("A ") else "guide" if name.startswith("D ")
                       else "textbook" if name.startswith("guide + textbook") else None)
                if tag:
                    (a.out / f"{d.name}_{tag}_rows.json").write_text(json.dumps(rows))
                s = res["variants"][name]["all"]
                print(f"  {name:<42} anchor {s['anchor_px_median']:5.2f} px (still {s['anchor_px_still_median']:.2f}, "
                      f"moving {s['anchor_px_moving_median']:.2f})  jitter {s['jitter_px_still_mean']:.3f}  "
                      f"flips {s['flip_events']:3d} ev / {s['flip_frames']:4d} fr  rot {s['rot_err_deg_median']:.2f} deg  "
                      f"dist {s['dist_err_pct_median']:.2f}%  coverage {s['coverage']:.1%}")
        results[d.name] = res
    (a.out / ("sweep.json" if a.sweep else "results.json")).write_text(json.dumps(results, indent=1))
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
