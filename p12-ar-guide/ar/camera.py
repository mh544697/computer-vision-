"""Pinhole camera with lens distortion, and rigid poses."""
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
    size: tuple = (1280, 720)

    def save(self, path):
        Path(path).write_text(json.dumps({"K": np.asarray(self.K).tolist(), "dist": np.ravel(self.dist).tolist(),
                                          "size": list(self.size)}, indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return Camera(np.array(d["K"], float), np.array(d.get("dist", [0] * 5), float), tuple(d.get("size", (1280, 720))))

    @staticmethod
    def guess(w, h):
        """No calibration: a typical phone/webcam field of view (~65 deg), no distortion."""
        f = 0.78 * w
        return Camera(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5), (w, h))

    def for_size(self, w, h):
        """The same camera at another resolution (the phone records at 1080p, calibrated at 720p...).

        Valid when the aspect ratio is the same (a scaled image). A different aspect ratio usually
        means a crop: returns the scaled camera and False so the caller can warn."""
        w0, h0 = self.size
        if (w, h) == (w0, h0):
            return self, True
        sx, sy = w / w0, h / h0
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Camera(K, self.dist.copy(), (w, h)), abs(sx - sy) < 0.01

    def project(self, pts, rvec, tvec):
        p, _ = cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 1, 3), rvec, tvec, self.K, self.dist)
        return p.reshape(-1, 2)


def to_matrix(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def from_matrix(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def rotation_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))
