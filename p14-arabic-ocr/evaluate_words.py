#!/usr/bin/env python3
"""Word-level accuracy of the full reader (the brief's stretch goal).

  python evaluate_words.py --runs runs --cache data/cache --out docs --n 500

Words from the lexicon are assembled from AHCD *test* letters (writers never seen in training),
placed right to left with random gaps, sizes and baseline jitter; then read back:
segmentation (connected components + dot grouping) -> per-letter classifier -> decoding.
Reported separately, so each stage's errors are visible:
  segmentation   share of words split into the right number of letters
  oracle letters letter accuracy when the classifier gets the true letter boxes
  letters        letter accuracy after our own segmentation (words split correctly)
  words (raw)    every letter right
  words (lexicon) the dictionary word with the highest summed log-probability
Two spacings: normal, and "tight" (letters 3-7 px closer, some touching).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from arocr.data import load_split
from arocr.engine import predict
from arocr.models import Net
from arocr.words import LEXICON, decode, glyphs_for_classifier, render_word, segment


def load_best(runs, checkpoint=None):
    runs = Path(runs)
    if checkpoint is None:
        best, bv = None, -1
        for line in (runs / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            ck = runs / "checkpoints" / f"{r['run_id']}.pt"
            if ck.exists() and r.get("val_acc", 0) > bv and r["config"].get("train_on") == ["ahcd"]:
                best, bv = ck, r["val_acc"]
        if best is None:
            raise SystemExit(f"no checkpoint in {runs}/checkpoints (run_experiments.py --save-checkpoints)")
        checkpoint = best
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = Net(ck["backbone"], len(ck["classes"]), pretrained=False)
    net.load_state_dict(ck["state"])
    return net.eval(), ck, Path(checkpoint)


def read(net, ck, img, ink_is_dark=None):
    """Image -> (segments, probabilities (L, 28))."""
    seg = segment(img, ink_is_dark=ink_is_dark)
    if not seg:
        return seg, np.zeros((0, 28))
    g = glyphs_for_classifier(seg, 64)
    if ck.get("variant") == "raw":
        g = np.stack([cv2.resize(s[2], (64, 64)) for s in seg])
    return seg, predict(net, g, ck["input_size"])


def evaluate(net, ck, pools, n, rng, tight=False):
    st = {"words": 0, "seg_ok": 0, "letters": 0, "letters_ok": 0, "oracle_letters": 0, "oracle_ok": 0,
          "word_raw_ok": 0, "word_lex_ok": 0, "examples": []}
    for k in range(n):
        word = LEXICON[int(rng.integers(len(LEXICON)))]
        img, labels, spans = render_word(word, pools, rng, tight=tight)
        # oracle: the true letter boxes
        og = []
        for x0, x1 in spans:
            col = img[:, max(0, x0):x1]
            og.append(col)
        po = predict(net, glyphs_for_classifier([(0, 0, g) for g in og], 64), ck["input_size"])
        st["oracle_letters"] += len(labels)
        st["oracle_ok"] += int((po.argmax(1) == np.array(labels)).sum())
        seg, p = read(net, ck, img, ink_is_dark=False)
        st["words"] += 1
        ok = len(seg) == len(labels)
        st["seg_ok"] += ok
        raw, lex, _ = decode(p) if len(p) else ("", None, None)
        if ok:
            st["letters"] += len(labels)
            st["letters_ok"] += int((p.argmax(1) == np.array(labels)).sum())
        st["word_raw_ok"] += raw == word
        st["word_lex_ok"] += (lex if lex is not None else raw) == word
        if len(st["examples"]) < 6:
            st["examples"].append({"img": img, "seg": [(a, b) for a, b, _ in seg], "truth": word, "raw": raw, "lex": lex})
    w = max(st["words"], 1)
    return {"n": st["words"], "segmentation": st["seg_ok"] / w,
            "oracle_letter_acc": st["oracle_ok"] / max(st["oracle_letters"], 1),
            "letter_acc": st["letters_ok"] / max(st["letters"], 1), "word_acc_raw": st["word_raw_ok"] / w,
            "word_acc_lexicon": st["word_lex_ok"] / w}, st["examples"]


def figure(examples, path):
    rows = []
    for e in examples:
        im = cv2.cvtColor(255 - e["img"], cv2.COLOR_GRAY2BGR)
        for a, b in e["seg"]:
            cv2.rectangle(im, (a, 2), (b - 1, im.shape[0] - 3), (230, 125, 37), 1)
        im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        rows.append(im)
    w = max(r.shape[1] for r in rows)
    pad = [cv2.copyMakeBorder(r, 4, 4, 4, 4 + w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite(str(path), np.vstack(pad))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    net, ck, path = load_best(a.runs, a.checkpoint)
    x, y, _ = load_split(a.cache, "ahcd_raw_test")
    pools = {c: x[y == c] for c in range(28)}
    res = {"checkpoint": path.name, "backbone": ck["backbone"], "lexicon_words": len(LEXICON)}
    for tight in (False, True):
        r, ex = evaluate(net, ck, pools, a.n, np.random.default_rng(a.seed), tight)
        res["tight" if tight else "normal"] = r
        print(f"{'tight' if tight else 'normal'} spacing: segmentation {r['segmentation']:.1%}, letters {r['letter_acc']:.1%} "
              f"(oracle boxes {r['oracle_letter_acc']:.1%}), words raw {r['word_acc_raw']:.1%}, with lexicon "
              f"{r['word_acc_lexicon']:.1%}")
        if not tight:
            figure(ex, a.out / "words.png")
    (a.runs / "words.json").write_text(json.dumps(res, indent=1))
    print(f"-> {a.runs / 'words.json'}, {a.out / 'words.png'}")


if __name__ == "__main__":
    main()
