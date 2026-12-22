"""The scale reference: an ID-1 card (default) or a printed ArUco marker.

Either gives four image corners with known positions in millimetres on the table, hence
the camera pose (solvePnP). The ArUco marker (DICT_4X4_50, any id, printed at a known size,
40 mm by default) is found reliably on any surface, including white paper, where a white
card has no visible edge.
"""
from __future__ import annotations

import cv2
import numpy as np

from .card import ID1_MM, card_candidates, card_pose, refine_card
from .geometry import camera_centre


def find_aruco(img):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(img)
    if ids is None or len(ids) == 0:
        return None
    k = int(np.argmax([cv2.contourArea(c.reshape(-1, 2)) for c in corners]))   # the biggest marker
    return corners[k].reshape(4, 2).astype(np.float64)


def aruco_pose(corners, cam, marker_mm):
    """ArUco corner order is top-left, top-right, bottom-right, bottom-left of the marker."""
    m = marker_mm
    obj = np.array([[0, m, 0], [m, m, 0], [m, 0, 0], [0, 0, 0]], np.float64)     # Z towards the camera
    ok, rvec, tvec = cv2.solvePnP(obj, corners, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError("ArUco marker found, but its pose could not be solved")
    rvec, tvec = cv2.solvePnPRefineLM(obj, corners, cam.K, cam.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    return rvec, tvec, float(np.abs(proj.reshape(-1, 2) - corners).max())


def locate(img, cam, reference="card", marker_mm=40.0):
    """-> (corners (4, 2) px, rvec, tvec, corner fit error px, exclusion polygon, white polygon, mm per side)"""
    if reference == "aruco":
        q = find_aruco(img)
        if q is None:
            raise RuntimeError("ArUco marker not found: print it (DICT_4X4_50) at the stated size, keep it flat and in view")
        rvec, tvec, err = aruco_pose(q, cam, marker_mm)
        c = q.mean(0)
        slip = c + (q - c) * 1.4             # the white margin around the printed marker
        quiet = c + (q - c) * 1.3
        return q, rvec, tvec, err, slip, (quiet, q), marker_mm
    # try the card-like quadrilaterals in turn: the real card is the one whose corners fit an
    # 85.6 x 54 mm rectangle (wood grain or a book edge also make rectangles, of the wrong shape)
    for q in card_candidates(img):
        q = refine_card(img, q)
        try:
            rvec, tvec, err, q = card_pose(q, cam)
        except RuntimeError:
            continue
        height = camera_centre(rvec, tvec)[2]
        if err <= 2.5 and 80 <= height <= 1500:
            return q, rvec, tvec, err, q, (q, None), ID1_MM[0]
    raise RuntimeError("reference card not found: put the ID-1 card flat next to the fruit, on a surface "
                       "that contrasts with it (on white paper, use a printed ArUco marker: --reference aruco)")
