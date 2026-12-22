"""Parking bays and how each one is sampled from a frame.

A bay is either
  * a rectangle on the ground in metres ("world"), projected through the calibrated
    camera (lens distortion included), or
  * four image corners ("image"), e.g. polygons drawn by hand or taken from the
    PKLot annotations, with no calibration.
Either way every bay is resampled into the same canonical patch (PATCH_W x PATCH_H,
the bay's width x depth, inset a little so painted lines stay out), so the features
mean the same thing for a near bay and a far one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera

PATCH_W, PATCH_H = 32, 64
INSET = 0.12            # fraction of the bay trimmed on every side (lines, neighbours' wheels)


@dataclass
class Bay:
    id: str
    world: np.ndarray | None = None      # (4, 2) metres, order: front-left, front-right, back-right, back-left
    image: np.ndarray | None = None      # (4, 2) pixels, same order


@dataclass
class Lot:
    bays: list
    camera: Camera | None = None
    aisles: list = field(default_factory=list)   # [(x0, y0, x1, y1)] metres: lighting reference
    reference: str | None = None                  # image the bays were defined on (stabiliser reference)
    _maps: dict = field(default_factory=dict, repr=False)

    # ---- layout --------------------------------------------------------------
    @staticmethod
    def from_rows(rows):
        """rows: [{name, origin [x,y], count, bay_width, bay_depth, along [dx,dy], depth [dx,dy]}]"""
        bays = []
        for r in rows:
            o = np.array(r["origin"], float)
            a = np.array(r.get("along", [1, 0]), float)
            d = np.array(r.get("depth", [0, 1]), float)
            a, d = a / np.linalg.norm(a), d / np.linalg.norm(d)
            w, dep = r["bay_width"], r["bay_depth"]
            for k in range(r["count"]):
                p0 = o + k * w * a
                bays.append(Bay(f"{r['name']}{k + 1}", world=np.array([p0, p0 + w * a, p0 + w * a + dep * d, p0 + dep * d])))
        return bays

    # ---- sampling ------------------------------------------------------------
    def bay_grid(self, bay, w=PATCH_W, h=PATCH_H, inset=INSET, z=0.0):
        """Source pixel coordinates (h, w, 2) of the canonical patch of `bay`, sampled on the
        horizontal plane at height z metres (z > 0 needs a calibrated camera)."""
        u = (np.arange(w) + 0.5) / w * (1 - 2 * inset) + inset
        v = (np.arange(h) + 0.5) / h * (1 - 2 * inset) + inset
        U, V = np.meshgrid(u, v)
        if bay.world is not None:
            q = bay.world
            P = ((1 - U) * (1 - V))[..., None] * q[0] + (U * (1 - V))[..., None] * q[1] \
                + (U * V)[..., None] * q[2] + ((1 - U) * V)[..., None] * q[3]
            P = np.c_[P.reshape(-1, 2), np.full(h * w, z)]
            return self.camera.project(P).reshape(h, w, 2).astype(np.float32)
        src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        Hm = cv2.getPerspectiveTransform(src, np.float32(bay.image))
        pts = cv2.perspectiveTransform(np.c_[U.ravel(), V.ravel()][None].astype(np.float64), Hm)[0]
        return pts.reshape(h, w, 2).astype(np.float32)

    def maps(self, z=0.0):
        key = ("bays", float(z))
        if key not in self._maps:
            self._maps[key] = {}
            for b in self.bays:
                g = self.bay_grid(b, z=z if b.world is not None else 0.0)
                self._maps[key][b.id] = (g[..., 0].copy(), g[..., 1].copy())
        return self._maps[key]

    def patches(self, frame, shift=(0.0, 0.0), z=0.0):
        """Canonical patch of every bay (BGR uint8) on the plane at height z, with a global
        frame shift (stabilisation)."""
        out = []
        maps = self.maps(z)
        for b in self.bays:
            mx, my = maps[b.id]
            out.append(cv2.remap(frame, mx + np.float32(shift[0]), my + np.float32(shift[1]),
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        return out

    def aisle_patches(self, frame, shift=(0.0, 0.0)):
        if not self.aisles or self.camera is None:
            return []
        if "_aisles" not in self._maps:
            self._maps["_aisles"] = [self.bay_grid(Bay("a", world=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])),
                                                   48, 24, 0.0) for x0, y0, x1, y1 in self.aisles]
        return [cv2.remap(frame, g[..., 0] + np.float32(shift[0]), g[..., 1] + np.float32(shift[1]), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE) for g in self._maps["_aisles"]]

    def outline(self, bay, n=12):
        """Bay outline in pixels (curved by lens distortion when calibrated)."""
        if bay.world is None:
            return np.asarray(bay.image, np.float32)
        q = bay.world
        pts = [q[i] + t * (q[(i + 1) % 4] - q[i]) for i in range(4) for t in np.linspace(0, 1, n, endpoint=False)]
        return self.camera.project(np.array(pts)).astype(np.float32)

    # ---- I/O -------------------------------------------------------------------
    def to_json(self):
        d = {"bays": [{"id": b.id, **({"world": np.round(b.world, 4).tolist()} if b.world is not None else {}),
                       **({"image": np.round(b.image, 2).tolist()} if b.image is not None else {})} for b in self.bays],
             "aisles": [list(map(float, a)) for a in self.aisles]}
        if self.reference:
            d["reference"] = self.reference
        if self.camera is not None:
            d["camera"] = self.camera.to_json()
        return d

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        bays = [Bay(b["id"], np.array(b["world"], float) if "world" in b else None,
                    np.array(b["image"], float) if "image" in b else None) for b in d["bays"]]
        cam = Camera.from_json(d["camera"]) if "camera" in d else None
        if any(b.world is not None for b in bays) and cam is None:
            raise ValueError("bays given in metres need a calibrated camera in the lot file")
        ref = d.get("reference")
        if ref and not Path(ref).is_absolute():
            ref = str(Path(path).parent / ref)          # stored next to the lot file
        return Lot(bays, cam, [tuple(a) for a in d.get("aisles", [])], ref)

    def reference_image(self):
        """The frame the bays were defined on, or None."""
        if self.reference and Path(self.reference).exists():
            return cv2.imread(self.reference)
        return None
