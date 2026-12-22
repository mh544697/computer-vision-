"""Pinhole camera with lens distortion, and its pose over the car-park ground plane.

World frame: metres, Z up, the car-park surface is Z = 0.
Intrinsics (K, dist) come from a chessboard calibration (calibrate_camera.py);
the pose (rvec, tvec) from >= 4 measured ground points clicked in a frame
(define_lot.py, cv2.solvePnP).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    size: tuple = (1280, 720)          # (width, height) of the frames

    # ---- projection ---------------------------------------------------------
    def project(self, pts, distort=True):
        """World points (N, 3) or ground points (N, 2) -> pixel coordinates (N, 2)."""
        p = np.asarray(pts, np.float64).reshape(-1, np.asarray(pts).shape[-1])
        if p.shape[1] == 2:
            p = np.c_[p, np.zeros(len(p))]
        d = self.dist if distort else np.zeros(5)
        img, _ = cv2.projectPoints(p.reshape(-1, 1, 3), self.rvec, self.tvec, self.K, d)
        return img.reshape(-1, 2)

    def centre(self):
        R, _ = cv2.Rodrigues(self.rvec)
        return (-R.T @ self.tvec.reshape(3)).ravel()

    # ---- I/O ------------------------------------------------------------------
    def to_json(self):
        d = {"K": np.asarray(self.K).tolist(), "dist": np.asarray(self.dist).ravel().tolist(),
             "size": list(self.size)}
        if self.rvec is not None:
            d["rvec"] = np.asarray(self.rvec).ravel().tolist()
            d["tvec"] = np.asarray(self.tvec).ravel().tolist()
        return d

    @staticmethod
    def from_json(d):
        cam = Camera(np.array(d["K"], np.float64), np.array(d.get("dist", [0] * 5), np.float64),
                     size=tuple(d.get("size", (1280, 720))))
        if "rvec" in d:
            cam.rvec = np.array(d["rvec"], np.float64).reshape(3, 1)
            cam.tvec = np.array(d["tvec"], np.float64).reshape(3, 1)
        return cam

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path):
        return Camera.from_json(json.loads(Path(path).read_text()))


def look_at(eye, target, up=(0, 0, 1)):
    """rvec, tvec of a camera at `eye` looking at `target` (x right, y down, z forward)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    return rvec, (-R @ eye).reshape(3, 1)


def pose_from_ground_points(world_xy, image_uv, K, dist):
    """Camera pose from >= 4 ground points with known metric positions (Z = 0)."""
    obj = np.c_[np.asarray(world_xy, np.float64), np.zeros(len(world_xy))]
    img = np.asarray(image_uv, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed: check the reference points")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    return rvec, tvec, err
