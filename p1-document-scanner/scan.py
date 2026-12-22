#!/usr/bin/env python3
"""Scan phone photos of pages / ID cards into flat, clean scans (+ optional PDF).

Examples
  python scan.py photo.jpg                          # -> out/photo_scan.png
  python scan.py --folder photos/ --pdf notes.pdf   # batch + searchable PDF
  python scan.py card.jpg --aspect id1 --mode color # ID card, keep colour
  python scan.py page.jpg --manual                  # adjust corners by dragging (needs a screen)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner import MODES, ASPECTS, detect_document, draw_detection, enhance, images_to_pdf, warp_document
from scanner.detect import Detection

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def manual_adjust(img, det: Detection) -> np.ndarray | None:
    """Drag the 4 corners with the mouse. Enter = accept, r = reset, Esc = skip."""
    h, w = img.shape[:2]
    s = min(1.0, 1000 / max(h, w))
    view = cv2.resize(img, (int(w * s), int(h * s)))
    start = det.corners * s
    pts = start.copy()
    state = {"drag": -1}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            d = np.linalg.norm(pts - [x, y], axis=1)
            state["drag"] = int(np.argmin(d)) if d.min() < 40 else -1
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"] >= 0:
            pts[state["drag"]] = [x, y]
        elif ev == cv2.EVENT_LBUTTONUP:
            state["drag"] = -1

    win = "Adjust corners - Enter: accept | r: reset | Esc: skip"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = view.copy()
        cv2.polylines(vis, [pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(vis, tuple(p.astype(int)), 8, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # closed with the window's X = skip
            return None
        if k in (13, 10):
            cv2.destroyWindow(win)
            return pts / s
        if k == ord("r"):
            pts[:] = start
        if k == 27:
            cv2.destroyWindow(win)
            return None


def display_available() -> bool:
    """A window can only open with a screen. On Linux without one (Colab, SSH,
    a lab server) OpenCV's Qt backend aborts the whole process instead of
    raising an error, so never try there. SCAN_NO_WINDOW=1 forces "no screen"
    on any system (used by the tests so they never pop up a window)."""
    if os.environ.get("SCAN_NO_WINDOW") == "1":
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def unique_stem(path: Path, used: set) -> str:
    stem, k = path.stem, 2
    while stem in used:
        stem = f"{path.stem}_{k}"
        k += 1
    used.add(stem)
    return stem


def scan_one(path: Path, out_dir: Path, mode: str, aspect, max_side, manual: bool, debug: bool, used: set):
    """Returns (output path or None, status) with status ok | check | none | unreadable."""
    img = cv2.imread(str(path))
    if img is None:
        print(f"  {path.name:30s} ! cannot read this file, skipped")
        return None, "unreadable"
    det = detect_document(img)
    if manual:
        pts = manual_adjust(img, det)
        if pts is not None:
            det = Detection(pts.astype(np.float32), "manual", confidence=1.0)
    status = "none" if det.method == "none" else ("check" if det.confidence < 0.6 else "ok")
    page, _ = warp_document(img, det.corners, aspect=aspect, max_side=max_side)
    scan = enhance(page, mode)
    stem = unique_stem(path, used)
    out = out_dir / f"{stem}_scan.png"
    cv2.imwrite(str(out), scan)
    if debug:
        cv2.imwrite(str(out_dir / f"{stem}_detect.jpg"), draw_detection(img, det))
    note = {"ok": "", "check": "  <- low confidence, check it",
            "none": "  <- no outline found: kept the whole photo (fine if the page fills the frame)"}[status]
    print(f"  {path.name:30s} {det.method:10s} conf {det.confidence:.2f} -> {out.name} {scan.shape[1]}x{scan.shape[0]}{note}")
    return out, status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path, help="input photos")
    ap.add_argument("--folder", type=Path, help="scan every image in this folder")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"), help="output folder (default: out/)")
    ap.add_argument("--mode", choices=MODES, default="bw", help="bw (default), gray, color, none")
    ap.add_argument("--aspect", default="auto", choices=["auto", *ASPECTS],
                    help="force a paper aspect ratio (a4, letter, a5, id1) instead of measuring it")
    ap.add_argument("--max-side", type=int, default=2200, help="cap output resolution (px)")
    ap.add_argument("--manual", action="store_true", help="open the corner-adjust window for every photo (needs a screen)")
    ap.add_argument("--pdf", type=Path, help="also write all scans to this PDF")
    ap.add_argument("--lang", default="eng", help="Tesseract languages for the PDF text layer, e.g. eng+ara")
    ap.add_argument("--no-ocr", action="store_true", help="write an image-only PDF")
    ap.add_argument("--debug", action="store_true", help="save the detected outline next to each scan")
    ap.add_argument("--keep-unfound", action="store_true",
                    help="put photos with no detected outline into the PDF too (close-ups where the page fills the frame)")
    a = ap.parse_args(argv)

    if a.manual and not display_available():
        ap.error("--manual needs a screen (no display found). Run it on your own computer, "
                 "or drop --manual and use --debug to see what was detected.")
    paths = list(a.images)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        ap.error("give image paths or --folder")
    a.out.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {len(paths)} image(s) -> {a.out}/")
    used, results = set(), []
    for p in paths:
        results.append((p, *scan_one(p, a.out, a.mode, a.aspect, a.max_side, a.manual, a.debug, used)))
    keep = ("ok", "check", "none") if a.keep_unfound else ("ok", "check")
    good = [o for _, o, st in results if o is not None and st in keep]
    missing = [p.name for p, _, st in results if st == "none"]
    if a.pdf and good:
        pdf = a.pdf if a.pdf.suffix.lower() == ".pdf" else a.pdf.with_name(a.pdf.name + ".pdf")
        kind = images_to_pdf(good, pdf, searchable=not a.no_ocr, lang=a.lang)
        print(f"PDF ({kind}, {len(good)} pages) -> {pdf}")
    checks = [p.name for p, _, st in results if st == "check"]
    if checks:
        print(f"{len(checks)} low-confidence scan(s), worth a look: {', '.join(checks)}")
    if missing:
        left_out = " (left out of the PDF; add --keep-unfound to include them)" if a.pdf and not a.keep_unfound else ""
        print(f"{len(missing)} photo(s) with no outline found{left_out}: {', '.join(missing)}.\n"
              f"  If the page did not fill the frame, rerun those with --manual on a computer with a screen.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
