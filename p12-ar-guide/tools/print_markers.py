#!/usr/bin/env python3
"""Printable ArUco markers (DICT_4X4_50) at true size, 300 dpi A4 PNG (two per page up to 100 mm).

  python tools/print_markers.py 3 7 12 21 --size-mm 100 --out out/markers

Print at 100 % ("actual size", not "fit to page"), then measure the black square with a ruler:
the size in exhibits.json must be what you measure, or every distance is off by the same
factor. Leave the white margin around the black square: the detector needs it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

DPI = 300
A4 = (210, 297)                      # mm


def mm(x):
    return int(round(x / 25.4 * DPI))


def page(ids, size_mm):
    w, h = mm(A4[0]), mm(A4[1])
    img = np.full((h, w), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    s = mm(size_mm)
    q = mm(15)                                                       # quiet zone, cut line around it
    block = size_mm + 30 + 13                                        # marker + quiet zone + caption, mm
    top = (A4[1] - len(ids) * block) / 2                             # centred on the page
    for k, mid in enumerate(ids):
        x0, y0 = (w - s) // 2, mm(top + k * block + 15)
        img[y0:y0 + s, x0:x0 + s] = cv2.aruco.generateImageMarker(d, int(mid), s)
        cv2.rectangle(img, (x0 - q, y0 - q), (x0 + s + q, y0 + s + q), 150, 3)
        txt = f"ArUco 4x4_50  id {mid}   black square = {size_mm:g} mm"
        cv2.putText(img, txt, (x0 - q, y0 + s + q + mm(5)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 60, 3, cv2.LINE_AA)
        bar_y = y0 + s + q + mm(10)                                  # a 50 mm bar to check the print scale
        cv2.line(img, (x0 - q, bar_y), (x0 - q + mm(50), bar_y), 0, 4)
        cv2.putText(img, "50 mm", (x0 - q + mm(52), bar_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 60, 3, cv2.LINE_AA)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", type=int, nargs="+")
    ap.add_argument("--size-mm", type=float, default=100.0)
    ap.add_argument("--out", type=Path, default=Path("out/markers"))
    a = ap.parse_args(argv)
    if any(not 0 <= i < 50 for i in a.ids):
        ap.error("DICT_4X4_50 ids are 0..49")
    if not 20 <= a.size_mm <= 170:
        ap.error("--size-mm must be 20..170 to fit A4 with its white margin")
    per_page = 2 if a.size_mm <= 100 else 1
    a.out.mkdir(parents=True, exist_ok=True)
    for p in range(0, len(a.ids), per_page):
        ids = a.ids[p:p + per_page]
        path = a.out / f"markers_{'_'.join(map(str, ids))}.png"
        cv2.imwrite(str(path), page(ids, a.size_mm))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
