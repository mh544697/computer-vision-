"""Pilgrim ID & luggage-tag rectifier: phone photo under harsh light -> flat, evenly lit, readable card.

  python rectify_tags.py samples/photos/id_shadow.jpg                 # -> out/
  python rectify_tags.py --folder my_photos/ --ocr -o out/            # + read the text (Tesseract)
  python rectify_tags.py photo.jpg --kind tag                          # force the card shape
  python rectify_tags.py photo.jpg --kind any                          # keep the estimated shape
  python rectify_tags.py photo.jpg --corners "412,310;1180,355;1140,820;380,760"   # manual corners

For each photo:
  <name>_detect.jpg     the outline found (green) or "card not found" (red)
  <name>_natural.jpg    flat card, colours kept: white balance on the card's paper + CLAHE
  <name>_readable.png   flat card, shadows and colour casts removed (illumination flattening) + CLAHE
  <name>.json           corners, estimated shape, card type, confidence, (with --ocr) the text
  <name>_text.txt       (with --ocr) the text read from the readable image
The card type comes from its real width/height, estimated from the perspective in the photo:
ID-1 (85.6 x 54 mm: national IDs, pilgrim cards, bank cards) or a 110 x 64 mm luggage tag.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tagfix import ocr
from tagfix.detect import draw_detection
from tagfix.pipeline import process

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--kind", choices=["auto", "id", "tag", "any"], default="auto")
    ap.add_argument("--corners", help='manual corners "x,y;x,y;x,y;x,y" (any order) for a single photo')
    ap.add_argument("--width", type=int, default=1000, help="width of the flat card in pixels")
    ap.add_argument("--ocr", action="store_true", help="read the text with Tesseract (if installed)")
    a = ap.parse_args(argv)
    paths = list(a.photos)
    if a.folder:
        paths += sorted(p for p in a.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        ap.error("no photos given")
    if a.corners and len(paths) != 1:
        ap.error("--corners works on one photo at a time")
    if a.ocr and not ocr.available():
        print("note: Tesseract not found, so no text is read. Install it (see tagfix/ocr.py) or drop --ocr.")
    a.out.mkdir(parents=True, exist_ok=True)
    corners = None
    if a.corners:
        corners = np.array([[float(v) for v in p.split(",")] for p in a.corners.split(";")])
        if corners.shape != (4, 2):
            ap.error("--corners needs exactly 4 points")
    missed, used = [], set()
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: cannot read this file as an image, skipped")
            missed.append(p.name)
            continue
        stem = p.stem
        while stem in used:
            stem += "_"
        used.add(stem)
        r = process(img, a.kind, corners, a.width, read_text=a.ocr and ocr.available())
        cv2.imwrite(str(a.out / f"{stem}_detect.jpg"), draw_detection(img, r.detection), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not r.detection.found:
            print(f"{p.name:28s} card not found (best side support {r.detection.support:.2f}): "
                  f"retake with the card on a contrasting surface, or pass --corners")
            missed.append(p.name)
            continue
        cv2.imwrite(str(a.out / f"{stem}_natural.jpg"), r.natural, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(a.out / f"{stem}_readable.png"), r.readable)
        info = {"photo": p.name, "corners": np.round(r.quad, 1).tolist(), "aspect": round(r.aspect, 3),
                "kind": r.kind or "other", "confidence": round(r.detection.support, 3),
                "method": r.detection.method, "rotated": r.rotated}
        if r.text:
            info["text"] = r.text
            info["ocr_confidence"] = round(r.ocr_conf, 1)
            (a.out / f"{stem}_text.txt").write_text(r.text, encoding="utf-8")
        (a.out / f"{stem}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        line = (f"{p.name:28s} {info['kind']:5s} aspect {r.aspect:.2f}  confidence {r.detection.support:.2f}"
                f"  ({r.detection.method})")
        if r.text:
            first = " / ".join(t for t in r.text.splitlines() if len(t.strip()) > 3)[:70]
            line += f"\n{'':28s} text: {first}"
        print(line)
    print(f"-> {a.out}/  ({len(paths) - len(missed)} of {len(paths)} cards rectified)")
    return 0 if len(missed) < len(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
