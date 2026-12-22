#!/usr/bin/env python3
"""AR museum & campus guide: point a camera at an exhibit's marker and its information card
appears on the wall beside it, in perspective, and stays there as you move.

  python ar_guide.py data/tour1/tour.mp4 --exhibits data/tour1/exhibits.json --calib out/camera.json -o out/tour1_ar.mp4
  python ar_guide.py --camera 0 --exhibits samples/exhibits/exhibits.json --calib out/camera.json --show
  python ar_guide.py my_photos/ --exhibits samples/exhibits/exhibits.json -o out/photos

exhibits.json maps each anchor to its card:
  "aruco:7":           {"title": ..., "lines": [...], "colour": [B, G, R], "size_mm": 100}
  "image:label_glass": {"title": ..., "lines": [...], "image": "label_glass.png", "width_mm": 210, "height_mm": 148}
(image paths are relative to exhibits.json; optional "card_mm", "gap_mm", "card_offset_mm").

Writes the annotated video (or one image per photo), a per-frame log (JSON: every detection and
every pose) and prints a visit summary: which exhibits were seen, when and for how long.
Without --calib a typical phone field of view is assumed: the cards still land roughly in
place, but distances are off by the focal-length error (see the README).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ar.camera import Camera
from ar.flow import FlowPropagator
from ar.markers import MarkerSet
from ar.pose import Tracker
from ar.render import Renderer

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Guide:
    """Detection -> pose tracking -> rendering, one frame at a time."""

    def __init__(self, exhibits_path, cam: Camera | None, fps=30.0, smooth=False, disambiguate=True, method="ippe",
                 subpix=True, min_cutoff=3.0, beta=0.3, beta_rot=30.0, hold=6, carry=True):
        exhibits_path = Path(exhibits_path)
        self.exhibits = json.loads(exhibits_path.read_text())
        self.finder = MarkerSet(self.exhibits, exhibits_path.parent, subpix=subpix)
        self.flow = FlowPropagator() if carry else None
        self.cam_in = cam
        self.cam = None
        self.opts = dict(fps=fps, smooth=smooth, disambiguate=disambiguate, method=method, min_cutoff=min_cutoff,
                         beta=beta, beta_rot=beta_rot, hold=hold)
        self.tracker = self.renderer = None
        self.warnings = []

    def _setup(self, w, h):
        if self.cam_in is None:
            self.cam = Camera.guess(w, h)
            self.warnings.append(f"no calibration: assuming f = {self.cam.K[0, 0]:.0f} px; distances are approximate")
        else:
            self.cam, same_aspect = self.cam_in.for_size(w, h)
            if (w, h) != tuple(self.cam_in.size):
                self.warnings.append(f"calibrated at {self.cam_in.size[0]}x{self.cam_in.size[1]}, frames are {w}x{h}: "
                                     "intrinsics rescaled" + ("" if same_aspect else
                                                              " (different aspect ratio: likely a crop, recalibrate)"))
        self.tracker = Tracker(self.cam, **self.opts)
        self.renderer = Renderer(self.cam, self.exhibits)

    def reset(self):
        """Forget all tracks (unrelated photos, or a cut in the video)."""
        self.finder.reset()
        if self.flow is not None:
            self.flow.reset()
        if self.tracker is not None:
            self.tracker.tracks.clear()

    def step(self, frame):
        h, w = frame.shape[:2]
        if self.cam is None or tuple(self.cam.size) != (w, h):
            self._setup(w, h)
        dets = self.finder(frame)
        if self.flow is not None:
            dets = self.flow(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame, dets)
        tracks = self.tracker.update(dets)
        return dets, tracks

    def draw(self, frame, dets, tracks, hud=True):
        out = self.renderer.draw(frame, tracks, dets)
        if hud:
            seen = [(self.exhibits[k]["title"], float(np.linalg.norm(t.tvec)) / 1000) for k, t in sorted(tracks.items())
                    if t.age == 0 and k in self.exhibits]
            text = "   ".join(f"{n}  {d:.1f} m" for n, d in seen) or "point the camera at an exhibit marker"
            h = out.shape[0]
            bar = out[h - 40:].copy()
            cv2.rectangle(bar, (0, 0), (bar.shape[1], 40), (20, 20, 20), -1)
            out[h - 40:] = cv2.addWeighted(bar, 0.6, out[h - 40:], 0.4, 0)
            cv2.putText(out, text, (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def frames_from(source, camera_index):
    """Yields (frame, name) and the fps; a folder yields still photos."""
    if camera_index is not None:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise SystemExit(f"camera {camera_index} could not be opened")
        return _video(cap, "camera"), cap.get(cv2.CAP_PROP_FPS) or 30.0, False
    source = Path(source)
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXT)
        if not paths:
            raise SystemExit(f"no images in {source}")
        return ((cv2.imread(str(p)), p.stem) for p in paths), 30.0, True
    if source.suffix.lower() in IMG_EXT:
        return iter([(cv2.imread(str(source)), source.stem)]), 30.0, True
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"could not open {source}")
    return _video(cap, source.stem), cap.get(cv2.CAP_PROP_FPS) or 30.0, False


def _video(cap, name):
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f, f"{name}_{i:05d}"
        i += 1
    cap.release()


def visit_summary(seen_frames, exhibits, fps, gap_s=1.0):
    """{key: {title, seconds, first_s, last_s, visits}} from the frames each anchor was detected in."""
    out = {}
    for k, frames in seen_frames.items():
        frames = sorted(frames)
        visits = 1 + sum(1 for a, b in zip(frames, frames[1:]) if (b - a) / fps > gap_s)
        out[k] = {"title": exhibits.get(k, {}).get("title", k), "seconds": round(len(frames) / fps, 1),
                  "first_s": round(frames[0] / fps, 1), "last_s": round(frames[-1] / fps, 1), "visits": visits}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["first_s"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="video file, image, or folder of images")
    ap.add_argument("--camera", type=int, help="live camera index instead of a file")
    ap.add_argument("--exhibits", type=Path, required=True)
    ap.add_argument("--calib", type=Path, help="camera.json from calibrate_camera.py (strongly recommended)")
    ap.add_argument("-o", "--out", type=Path, help="annotated video (.mp4) or, for photos, a folder")
    ap.add_argument("--log", type=Path, help="per-frame JSON log (default: next to --out)")
    ap.add_argument("--show", action="store_true", help="live window (q quits)")
    ap.add_argument("--smooth", action="store_true", help="One-Euro filter on the pose (small/distant markers, noisy video)")
    ap.add_argument("--no-disambiguate", action="store_true", help="always take the best-fitting PnP solution")
    ap.add_argument("--no-carry", action="store_true", help="hold the last pose through dropouts instead of "
                    "carrying the marker with the optical-flow homography")
    ap.add_argument("--pnp", choices=["ippe", "iterative"], default="ippe")
    ap.add_argument("--min-cutoff", type=float, default=3.0, help="with --smooth: Hz when still (lower = steadier)")
    ap.add_argument("--beta", type=float, default=0.3, help="with --smooth: speed response, translation")
    ap.add_argument("--beta-rot", type=float, default=30.0, help="with --smooth: speed response, rotation")
    a = ap.parse_args(argv)
    if a.source is None and a.camera is None:
        ap.error("give a video/photo/folder or --camera N")

    frames, fps, stills = frames_from(a.source, a.camera)
    cam = Camera.load(a.calib) if a.calib else None
    guide = Guide(a.exhibits, cam, fps=fps, smooth=a.smooth and not stills,
                  disambiguate=not a.no_disambiguate and not stills, method=a.pnp, min_cutoff=a.min_cutoff,
                  beta=a.beta, beta_rot=a.beta_rot, carry=not a.no_carry)
    writer, log, seen = None, [], {}
    if a.out and stills:
        a.out.mkdir(parents=True, exist_ok=True)
    t0, n = time.perf_counter(), 0
    for i, (frame, name) in enumerate(frames):
        if frame is None:
            print(f"  {name}: unreadable, skipped")
            continue
        if stills:
            guide.reset()
        dets, tracks = guide.step(frame)
        out = guide.draw(frame, dets, tracks)
        n += 1
        for d in dets:
            seen.setdefault(d.key, []).append(i)
        log.append({"frame": i, "name": name,
                    "detections": [{"key": d.key, "corners": d.corners.round(2).tolist(), "tracked": d.tracked}
                                   for d in dets],
                    "poses": {k: {"rvec": t.rvec.round(5).tolist(), "tvec_mm": t.tvec.round(1).tolist(),
                                  "raw_rvec": t.raw_rvec.round(5).tolist(), "raw_tvec_mm": t.raw_tvec.round(1).tolist(),
                                  "reproj_px": round(t.error_px, 3), "age": t.age} for k, t in tracks.items()}})
        if a.out and stills:
            cv2.imwrite(str(a.out / f"{name}_ar.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        elif a.out:
            if writer is None:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
        if a.show:
            cv2.imshow("AR guide", out)
            if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty("AR guide", cv2.WND_PROP_VISIBLE) < 1:
                break                                   # q, or the window closed with its X
    dt = time.perf_counter() - t0
    if writer is not None:
        writer.release()
    if a.show:
        cv2.destroyAllWindows()
    for w in dict.fromkeys(guide.warnings):
        print(f"  WARNING: {w}")
    if n == 0:
        print("no frames processed")
        return 1
    summary = visit_summary(seen, guide.exhibits, fps) if not stills else \
        {k: {"title": guide.exhibits.get(k, {}).get("title", k), "photos": len(v)} for k, v in seen.items()}
    print(f"{n} frames in {dt:.1f} s ({n / dt:.1f} fps)")
    if not summary:
        print("no exhibit markers found")
    for k, s in summary.items():
        if stills:
            print(f"  {s['title']:<22} ({k}): in {s['photos']} photo(s)")
        else:
            print(f"  {s['title']:<22} ({k}): {s['seconds']:5.1f} s on screen, first at {s['first_s']:.1f} s, "
                  f"{s['visits']} visit(s)")
    log_path = a.log or (a.out / "log.json" if (a.out and stills) else a.out.with_suffix(".json") if a.out else None)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps({"fps": fps, "frames": log, "summary": summary,
                                        "warnings": list(dict.fromkeys(guide.warnings))}))
        print(f"-> {a.out if a.out else ''}  log {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
