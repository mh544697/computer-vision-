"""Draw the exhibit information anchored to its marker.

The card is a rectangle in the marker's own plane (so on the wall, beside the exhibit): its
four 3D corners are projected with the marker pose (lens distortion included) and the card
image is warped into that quadrilateral. It therefore keeps its place on the wall, shrinks
with distance and foreshortens with the viewing angle, like a real label would.
"""
from __future__ import annotations

import textwrap

import cv2
import numpy as np


def card_image(info, w=520, h=320):
    """The 2D card: title bar, wrapped text lines, accent colour."""
    img = np.full((h, w, 3), 250, np.uint8)
    col = tuple(int(c) for c in info.get("colour", (40, 110, 200)))
    cv2.rectangle(img, (0, 0), (w, 64), col, -1)
    cv2.putText(img, info.get("title", "")[:28], (16, 44), cv2.FONT_HERSHEY_DUPLEX, 1.05, (255, 255, 255), 2, cv2.LINE_AA)
    y = 100
    for para in info.get("lines", []):
        for ln in textwrap.wrap(para, 36):
            cv2.putText(img, ln, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 1, cv2.LINE_AA)
            y += 30
            if y > h - 14:
                break
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 3)
    return img


class Renderer:
    def __init__(self, cam, exhibits):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # drawFrameAxes warns on every frame when an axis tip leaves the picture
        self.cam = cam
        self.exhibits = exhibits
        self.cards = {k: card_image(v) for k, v in exhibits.items()}

    def card_corners_3d(self, key, obj_pts):
        """Card rectangle (mm, marker frame): above the marker, centred, in its plane."""
        info = self.exhibits[key]
        cw, ch = info.get("card_mm", (240, 148))
        top = obj_pts[:, 1].max()
        gap = info.get("gap_mm", 25)
        ox, oy = info.get("card_offset_mm", (0, 0))
        y0 = top + gap + oy
        return np.array([[-cw / 2 + ox, y0 + ch, 0], [cw / 2 + ox, y0 + ch, 0], [cw / 2 + ox, y0, 0],
                         [-cw / 2 + ox, y0, 0]], np.float64), (np.array([ox, y0, 0.0]), np.array([0, top, 0.0]))

    def draw(self, frame, tracks, detections, show_axes=True, fade_frames=6):
        out = frame.copy()
        by_key = {d.key: d for d in detections}
        for key, tr in tracks.items():
            if key not in self.cards:
                continue
            obj = by_key[key].object_pts if key in by_key else self._obj_for(key)
            corners3d, (card_anchor, marker_top) = self.card_corners_3d(key, obj)
            q = self.cam.project(corners3d, tr.rvec, tr.tvec)
            if not np.all(np.isfinite(q)) or not cv2.isContourConvex(q.astype(np.float32)):
                continue
            alpha = 1.0 if tr.age == 0 else max(0.0, 1 - tr.age / (fade_frames + 1))
            card = self.cards[key]
            hc, wc = card.shape[:2]
            # warp and blend only inside the card's bounding box (the full frame costs ~5x more)
            x0, y0 = np.floor(q.min(axis=0)).astype(int)
            x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 1
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, out.shape[1]), min(y1, out.shape[0])
            if x1 > x0 and y1 > y0:
                Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [wc, 0], [wc, hc], [0, hc]]),
                                                 (q - [x0, y0]).astype(np.float32))
                size = (x1 - x0, y1 - y0)
                warped = cv2.warpPerspective(card, Hm, size, flags=cv2.INTER_LINEAR)
                mask = cv2.warpPerspective(np.full((hc, wc), 255, np.uint8), Hm, size)
                a = (mask.astype(np.float32) / 255 * 0.92 * alpha)[..., None]
                roi = out[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = (roi * (1 - a) + warped * a).astype(np.uint8)
            # leader line from the marker to the card
            p = self.cam.project(np.array([marker_top, card_anchor]), tr.rvec, tr.tvec).astype(int)
            cv2.line(out, tuple(p[0]), tuple(p[1]), (255, 255, 255), 2, cv2.LINE_AA)
            if show_axes and tr.age == 0:
                s = float(np.ptp(obj[:, 0])) * 0.5
                cv2.drawFrameAxes(out, self.cam.K, self.cam.dist, tr.rvec, tr.tvec, s, 2)
        for d in detections:
            cv2.polylines(out, [d.corners.round().astype(np.int32)], True, (0, 255, 255) if d.key in self.cards else
                          (120, 120, 120), 2, cv2.LINE_AA)
        return out

    def _obj_for(self, key):
        info = self.exhibits[key]
        if key.startswith("aruco:"):
            s = info["size_mm"] / 2
            return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
        w, h = info["width_mm"] / 2, info["height_mm"] / 2
        return np.array([[-w, h, 0], [w, h, 0], [w, -h, 0], [-w, -h, 0]], float)
