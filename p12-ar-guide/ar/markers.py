"""Find the anchors: ArUco markers and printed exhibit labels.

ArUco (DICT_4X4_50): fast, exact ids, sub-pixel corners; each id is one exhibit.
Image markers: any printed picture with enough texture (an exhibit label, a poster, a
building sign). ORB features of the reference image are matched to the frame (ratio test),
a RANSAC homography maps the reference rectangle into the frame, and the match is kept only
with enough inliers and a sane, convex quadrilateral; ECC alignment then refines it to ~1 px
and keeps the label tracked through frames where the features alone fail. This is the "custom
printed marker via homography" route of the brief; it needs no special pattern, at the price of
more compute and a smaller working range than ArUco.

Every detection gives four image corners with known positions in millimetres on the marker
(x right, y up, z out of the marker towards the viewer, origin at the centre).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    key: str                   # "aruco:7" or "image:label_a"
    corners: np.ndarray        # (4, 2) px: top-left, top-right, bottom-right, bottom-left (as printed)
    object_pts: np.ndarray     # (4, 3) mm in the marker frame
    score: float = 1.0
    tracked: bool = False      # image markers: found by ECC from the last frame, not by feature matching


def square_object(size_mm):
    s = size_mm / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def rect_object(w_mm, h_mm):
    return np.array([[-w_mm / 2, h_mm / 2, 0], [w_mm / 2, h_mm / 2, 0], [w_mm / 2, -h_mm / 2, 0],
                     [-w_mm / 2, -h_mm / 2, 0]], np.float64)


class ArucoFinder:
    def __init__(self, sizes_mm: dict, default_mm=100.0, subpix=True):
        self.sizes, self.default = sizes_mm, default_mm
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        p = cv2.aruco.DetectorParameters()
        if subpix:
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)

    def __call__(self, gray):
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            size = self.sizes.get(int(i), self.default)
            out.append(Detection(f"aruco:{int(i)}", c.reshape(4, 2).astype(np.float64), square_object(size)))
        return out


class ImageFinder:
    """A printed picture as an anchor: ORB + ratio test + RANSAC homography, refined by ECC.

    - The reference is described at ~400 px with a 10-level pyramid, so labels that appear
      only 100-250 px wide in the frame still match (at the original 840 px they did not).
    - The ORB homography is only as good as its few, clustered inliers (median corner error
      ~5 px). ECC (Evangelidis & Psarakis 2008) then aligns the whole reference to the frame,
      intensity-gain invariant, starting from that homography: ~1 px.
    - When ORB misses the label (blur, a small or slanted view), ECC alone, started from the
      last frame's homography, re-finds it if the correlation stays high. It aligns to the
      reference every time, so it cannot drift; a passer-by or a fast pan drops the correlation.
    """

    def __init__(self, name, ref_img, w_mm, h_mm, n_features=1500, min_inliers=25, max_side=400, nlevels=10,
                 ratio=0.75, refine=True, track=True, min_cc=0.95):
        self.name, self.w_mm, self.h_mm, self.min_inliers, self.ratio = name, w_mm, h_mm, min_inliers, ratio
        self.refine, self.track, self.min_cc = refine, track, min_cc
        g = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img
        self.ref_size = (float(g.shape[1]), float(g.shape[0]))
        self.scale = min(1.0, max_side / max(g.shape))
        small = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) if self.scale < 1 else g
        self.orb = cv2.ORB_create(n_features, scaleFactor=1.2, nlevels=nlevels)
        self.kp, self.des = self.orb.detectAndCompute(small, None)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.frame_orb = cv2.ORB_create(3000, scaleFactor=1.2, nlevels=8)
        self.gray_ref = g
        self.templates = {}
        self.last_H = None           # reference (full-size px) -> frame, from the previous frame

    def reset(self):
        self.last_H = None

    def _template(self, width):
        tw = int(np.clip(2 ** np.ceil(np.log2(max(width, 1))), 128, 512))     # a few cached sizes
        if tw not in self.templates:
            s = tw / self.ref_size[0]
            t = cv2.resize(self.gray_ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
            self.templates[tw] = (cv2.GaussianBlur(t, (0, 0), 0.7), s)
        return self.templates[tw]

    def _quad(self, H):
        W, Hh = self.ref_size
        return cv2.perspectiveTransform(np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])[None], H)[0].astype(np.float64)

    def _ecc(self, gray_f, H):
        """(refined H, correlation) or (None, 0)."""
        q = self._quad(H)
        width = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
        tmpl, s = self._template(width)
        Ht = (H @ np.diag([1 / s, 1 / s, 1.0])).astype(np.float32)
        Ht /= Ht[2, 2]
        try:
            cc, Hr = cv2.findTransformECC(tmpl, gray_f, Ht, cv2.MOTION_HOMOGRAPHY,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 5)
        except cv2.error:
            return None, 0.0
        Hr = Hr.astype(np.float64) @ np.diag([s, s, 1.0])
        return Hr / Hr[2, 2], float(cc)

    def _match(self, gray, frame_feats):
        kp, des = frame_feats if frame_feats is not None else self.frame_orb.detectAndCompute(gray, None)
        if des is None or self.des is None or len(kp) < 10:
            return None, 0
        good = [m[0] for m in self.matcher.knnMatch(self.des, des, k=2)
                if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < self.min_inliers:
            return None, 0
        src = np.float32([self.kp[m.queryIdx].pt for m in good]) / self.scale
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=2000, confidence=0.995)
        if H is None or inl.sum() < self.min_inliers:
            return None, 0
        return H, int(inl.sum())

    def _sane(self, H, shape):
        q = self._quad(H).astype(np.float32)
        if not np.all(np.isfinite(q)) or not cv2.isContourConvex(q) or cv2.contourArea(q) < 400:
            return False
        # not absurdly larger than the frame (a degenerate homography)
        return cv2.contourArea(q) < 4 * shape[0] * shape[1]

    def __call__(self, gray, frame_feats=None):
        H, n_inl = self._match(gray, frame_feats)
        tracked, score = False, float(n_inl)
        if H is not None and not self._sane(H, gray.shape):
            H = None
        if H is not None and self.refine:
            Hr, cc = self._ecc(gray.astype(np.float32), H)
            if Hr is not None and cc > 0.5 and self._sane(Hr, gray.shape):
                q0, q1 = self._quad(H), self._quad(Hr)
                side = np.linalg.norm(q0[1] - q0[0])
                if np.max(np.linalg.norm(q1 - q0, axis=1)) < 0.25 * side:      # a refinement, not a jump
                    H = Hr
        elif H is None and self.track and self.last_H is not None:
            Hr, cc = self._ecc(gray.astype(np.float32), self.last_H)
            if Hr is not None and cc >= self.min_cc and self._sane(Hr, gray.shape):
                H, tracked, score = Hr, True, cc
        self.last_H = H
        if H is None:
            return []
        return [Detection(f"image:{self.name}", self._quad(H), rect_object(self.w_mm, self.h_mm), score, tracked)]


class MarkerSet:
    """All anchors of one exhibition (from exhibits.json)."""

    def __init__(self, exhibits: dict, base_dir=".", subpix=True, refine=True, track=True):
        from pathlib import Path
        sizes = {int(k.split(":")[1]): v["size_mm"] for k, v in exhibits.items() if k.startswith("aruco:")}
        self.aruco = ArucoFinder(sizes, subpix=subpix) if sizes else None
        self.images = []
        for k, v in exhibits.items():
            if k.startswith("image:"):
                ref = cv2.imread(str(Path(base_dir) / v["image"]))
                if ref is None:
                    raise FileNotFoundError(f"reference image for {k} not found: {v['image']}")
                self.images.append(ImageFinder(k.split(":", 1)[1], ref, v["width_mm"], v["height_mm"], refine=refine,
                                               track=track))
        self.frame_orb = cv2.ORB_create(3000, scaleFactor=1.2, nlevels=8)
        self.keys = set(exhibits)

    def reset(self):
        for f in self.images:
            f.reset()

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        out = self.aruco(gray) if self.aruco else []
        if self.images:
            feats = self.frame_orb.detectAndCompute(gray, None)
            for f in self.images:
                out += f(gray, feats)
        return [d for d in out if d.key in self.keys]
