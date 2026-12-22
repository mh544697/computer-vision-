"""Camera-shake compensation: global image shift of each frame against a reference frame.

A pole-mounted camera sways a few pixels in the wind. Bays are small and far away (a
far bay is ~40 px wide), so a 4 px sway moves a bay's sample window onto the painted line
or the neighbour's car. Phase correlation of edge images gives the shift to sub-pixel
accuracy; parked cars come and go, but the painted lines, kerbs and asphalt texture
(most of the frame) do not move, so they decide the peak.
"""
from __future__ import annotations

import cv2
import numpy as np


class Stabilizer:
    def __init__(self, reference, scale=0.5, max_shift=25.0):
        self.scale, self.max_shift = scale, max_shift
        self.ref = self._prep(reference)
        self.win = cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)

    def _prep(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        m = cv2.magnitude(gx, gy)
        return m / (m.mean() + 1e-6)

    def shift(self, frame):
        """(dx, dy) in full-resolution pixels: where reference content now appears in `frame`.
        Returns (0, 0) when the correlation peak is weak (e.g. a car drove right past the lens)
        or the jump is implausibly large: on the test days, estimates above ~25 px were wrong
        more often than right, and the temporal smoothing already rides over one-frame gusts."""
        cur = self._prep(frame)
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, cur, self.win)
        dx, dy = dx / self.scale, dy / self.scale
        if resp < 0.05 or np.hypot(dx, dy) > self.max_shift:
            return 0.0, 0.0
        return float(dx), float(dy)
