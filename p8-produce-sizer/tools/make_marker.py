#!/usr/bin/env python3
"""Printable ArUco reference marker (DICT_4X4_50) at an exact size.

  python tools/make_marker.py --mm 40 -o samples/aruco_40mm.png

Prints at 600 dpi: print at 100% / "actual size", then measure the black square with a ruler
and pass that number as --marker-mm if your printer scaled it.
"""
import argparse

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm", type=float, default=40.0)
    ap.add_argument("--id", type=int, default=7)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("-o", "--out", default="aruco_40mm.png")
    a = ap.parse_args()
    px = int(round(a.mm / 25.4 * a.dpi))
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), a.id, px)
    margin = px // 3
    page = np.full((px + 2 * margin + 120, px + 2 * margin), 255, np.uint8)
    page[margin:margin + px, margin:margin + px] = mk
    t = f"ArUco 4x4_50 id {a.id}: black square = {a.mm:g} mm. Print at 100%."
    cv2.putText(page, t, (20, px + 2 * margin + 60), cv2.FONT_HERSHEY_SIMPLEX, px / 900, 0, max(1, px // 400), cv2.LINE_AA)
    cv2.imwrite(a.out, page)
    # embed the DPI so the print dialog shows the right size
    from PIL import Image
    Image.open(a.out).save(a.out, dpi=(a.dpi, a.dpi))
    print(f"{a.out}: {page.shape[1]}x{page.shape[0]} px at {a.dpi} dpi")


if __name__ == "__main__":
    main()
