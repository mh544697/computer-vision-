#!/usr/bin/env python3
"""Read a handwritten Arabic word from a photo or scan (letters written separately, right to left).

  python read_word.py my_word.jpg --runs runs                 # best checkpoint by validation accuracy
  python read_word.py my_word.jpg --checkpoint model.pt --out out/

Dark ink on light paper is detected and inverted automatically. Writes <name>_read.png with the
letter boxes and prints the raw reading and the closest lexicon word. Tips: a thick pen, one word
per photo, letters clearly apart, the paper filling most of the frame.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from arocr.data import CLASSES
from arocr.words import decode
from evaluate_words import load_best, read


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args(argv)
    net, ck, _ = load_best(a.runs, a.checkpoint)
    a.out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for p in a.images:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p}: unreadable")
            rc = 1
            continue
        if max(img.shape[:2]) > 1600:
            s = 1600 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        seg, prob = read(net, ck, img)
        if not seg:
            print(f"{p.name}: no ink found")
            continue
        raw, lex, _ = decode(prob)
        letters = ", ".join(f"{CLASSES[i]} {100 * prob[k, i]:.0f}%" for k, i in enumerate(prob.argmax(1)))
        print(f"{p.name}: {len(seg)} letters (right to left: {letters})")
        print(f"   raw reading: {raw}    closest lexicon word: {lex or '(no word of that length)'}")
        vis = img.copy()
        for x0, x1, _ in seg:
            cv2.rectangle(vis, (x0, 0), (x1 - 1, vis.shape[0] - 1), (230, 125, 37), 2)
        cv2.imwrite(str(a.out / f"{p.stem}_read.png"), vis)
    return rc


if __name__ == "__main__":
    sys.exit(main())
