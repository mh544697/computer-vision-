"""Carry an anchor through short detection dropouts with the frame-to-frame homography.

Fast pans blur the marker and the detector loses it for a few frames; holding the last pose
then leaves the card frozen on the screen while the wall moves (42 px median error on the
hard tour). But a hand-held pan is mostly a rotation, and a camera rotation moves every image
point by one homography; on a wall, one plane, any camera motion does. So: sparse
Lucas-Kanade flow on corners of the previous frame (at half size, forward-backward checked)
-> RANSAC homography -> applied to the last corners of every anchor that was seen (or carried)
in the previous frame but not found now. The carried corners go to PnP like a detection.
Limited to max_frames in a row (errors add up) and stopped when the flow is unreliable.
"""
from __future__ import annotations

import cv2
import numpy as np

from .markers import Detection


def frame_homography(prev_gray, gray, scale=0.5, max_corners=400, min_inliers=40):
    """Homography mapping prev -> current (full-size px), or None if the flow is unreliable."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return None
    a = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    p0 = cv2.goodFeaturesToTrack(a, max_corners, 0.01, 8, blockSize=7)
    if p0 is None or len(p0) < min_inliers:
        return None
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1) < 0.7)
    if ok.sum() < min_inliers:
        return None
    H, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
    if H is None or inl.sum() < min_inliers or inl.mean() < 0.5:
        return None
    S = np.diag([scale, scale, 1.0])
    return np.linalg.inv(S) @ H @ S


class FlowPropagator:
    def __init__(self, max_frames=15):
        self.max_frames = max_frames
        self.prev = None
        self.last = {}                   # key -> (corners, object_pts, frames since a real detection)

    def reset(self):
        self.prev, self.last = None, {}

    def __call__(self, gray, dets, H="compute"):
        found = {d.key for d in dets}
        lost = {k: v for k, v in self.last.items() if k not in found and v[2] < self.max_frames}
        out = list(dets)
        carried = {}
        if lost:
            if isinstance(H, str):
                H = frame_homography(self.prev, gray)
            if H is not None:
                h, w = gray.shape[:2]
                for k, (c, obj, n) in lost.items():
                    c2 = cv2.perspectiveTransform(c.reshape(1, -1, 2).astype(np.float64), H)[0]
                    centre = c2.mean(axis=0)
                    if 0 <= centre[0] < w and 0 <= centre[1] < h and cv2.isContourConvex(c2.astype(np.float32)):
                        out.append(Detection(k, c2, obj, score=0.0, tracked=True))
                        carried[k] = (c2, obj, n + 1)
        self.last = {d.key: (d.corners, d.object_pts, 0) for d in dets}
        self.last.update(carried)
        self.prev = gray
        return out
