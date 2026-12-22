"""Camera, table plane and ellipsoids.

Coordinates: millimetres in the *table frame* defined by the reference card. The card's
corner is the origin, X along its long edge, Y along its short edge, Z up out of the table.
A piece of fruit is an ellipsoid resting on the table: centre (x, y, c), semi-axes (a, b, c)
(a = half length, b = half width, c = half height), turned by `yaw` about Z.

Projection of an ellipsoid. A quadric Q (4x4, X^T Q X = 0) seen by a camera P = K [R | t]
has an outline in the image that is a conic C with   C* = P Q* P^T   (Q* = Q^-1, C = (C*)^-1),
see Hartley & Zisserman, Multiple View Geometry, 8.3. Matching that conic to the photographed
outline gives the fruit's true size; back-projecting the outline onto the table does not,
because the top of the fruit is not on the table.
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
    size: tuple = (1600, 1200)

    def save(self, path):
        Path(path).write_text(json.dumps({"K": self.K.tolist(), "dist": np.ravel(self.dist).tolist(),
                                          "size": list(self.size)}, indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return Camera(np.array(d["K"], float), np.array(d.get("dist", [0] * 5), float), tuple(d.get("size", (1600, 1200))))

    def undistort_points(self, pts):
        """Pixel points (N, 2) -> ideal (distortion-free) pixel points (N, 2)."""
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(p, self.K, self.dist, P=self.K).reshape(-1, 2)


def projection(K, rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    return K @ np.c_[R, np.asarray(tvec, float).reshape(3, 1)]


def plane_homography(K, rvec, tvec):
    """Ideal image pixels <- table (x, y) mm, Z = 0."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    return K @ np.c_[R[:, :2], np.asarray(tvec, float).reshape(3, 1)]


def camera_centre(rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    return (-R.T @ np.asarray(tvec, float).reshape(3)).ravel()


def ellipsoid_matrix(a, b, c, yaw):
    """M with (X - X0)^T M (X - X0) = 1 on the surface."""
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    return Rz @ np.diag([1 / a ** 2, 1 / b ** 2, 1 / c ** 2]) @ Rz.T


def ellipsoid_quadric(x, y, a, b, c, yaw):
    """4x4 quadric of an ellipsoid resting on the table (its centre is c above it)."""
    M = ellipsoid_matrix(a, b, c, yaw)
    X0 = np.array([x, y, c], float)
    Q = np.zeros((4, 4))
    Q[:3, :3] = M
    Q[:3, 3] = Q[3, :3] = -M @ X0
    Q[3, 3] = X0 @ M @ X0 - 1
    return Q


def outline_conic(P, Q):
    """Image conic C (3x3, symmetric, normalised) of the quadric's outline."""
    Cs = P @ np.linalg.inv(Q) @ P.T
    C = np.linalg.inv(Cs)
    C = 0.5 * (C + C.T)
    return C / np.linalg.norm(C)


def sampson(C, pts):
    """First-order geometric distance (px) of points (N, 2) from conic C."""
    u = np.c_[pts, np.ones(len(pts))]
    Cu = u @ C
    alg = np.sum(Cu * u, axis=1)
    grad = 2 * np.linalg.norm(Cu[:, :2], axis=1) + 1e-12
    return alg / grad


def conic_points(C, n=180):
    """Points on an ellipse conic (for drawing). Returns (n, 2) or None if not an ellipse."""
    A, B2, Cc = C[0, 0], C[0, 1], C[1, 1]
    D2, E2, F = C[0, 2], C[1, 2], C[2, 2]
    M = np.array([[A, B2], [B2, Cc]])
    if np.linalg.det(M) <= 0:
        return None
    centre = np.linalg.solve(M, -np.array([D2, E2]))
    k = -(centre @ np.array([D2, E2]) + F)
    w, V = np.linalg.eigh(M / k)
    if np.any(w <= 0):
        return None
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return centre + (V @ (np.vstack([np.cos(t) / np.sqrt(w[0]), np.sin(t) / np.sqrt(w[1])]))).T
