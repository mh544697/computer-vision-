"""Score detection, rectification and every light-correction preset on photos with ground truth.

  python evaluate.py data/heldout                       # all presets, detected corners
  python evaluate.py data/heldout --gt-corners          # true corners: isolates the light stage
  python evaluate.py data/heldout --raw                 # also OCR the unrectified photo (baseline)
  python evaluate.py data/dev --psm 4 6 11 --presets flat_clahe wb_clahe
  python evaluate.py data/dev --clahe-sweep             # CLAHE clip limit x tile grid

Per photo: is the card found (largest corner error < 2% of the card diagonal), and for each
preset the OCR of the five printed fields: exact (every character right) and the character
error rate of the best-matching substring (see tagfix.ocr.score_fields).
Needs Tesseract for the OCR columns (see tagfix/ocr.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tagfix import ocr  # noqa: E402
from tagfix.detect import detect_card  # noqa: E402
from tagfix.geometry import KINDS, corner_error, pick_kind, rectify  # noqa: E402
from tagfix.light import PRESETS, enhance  # noqa: E402
from tagfix.pipeline import landscape  # noqa: E402

CONDS = ["even", "sun", "shadow", "glare", "mixed"]


def load(folders):
    items = []
    for f in folders:
        for p in sorted((Path(f) / "photos").glob("*.jpg")):
            items.append((p, json.loads((Path(f) / "gt" / (p.stem + ".json")).read_text())))
    return items


def ocr_fields(img, fields, psm):
    text, conf = ocr.read(img, psm)
    sc = ocr.score_fields(fields, text)
    return {"exact": sum(v["exact"] for v in sc.values()), "n": len(sc),
            "cer": float(np.mean([min(1.0, v["cer"]) for v in sc.values()])), "conf": conf,
            "score": ocr.reading_score(text, conf)}


def run(items, presets, psms, use_gt, raw, sweep):
    rows = []
    for i, (p, gt) in enumerate(items):
        img = cv2.imread(str(p))
        qt = np.array(gt["corners"])
        diag = float(np.linalg.norm(qt[0] - qt[2]))
        t0 = time.perf_counter()
        det = detect_card(img)
        tdet = time.perf_counter() - t0
        err = corner_error(det.quad, qt) / diag if det.found else float("inf")
        row = {"photo": p.name, "folder": p.parent.parent.name, "kind": gt["kind"], "condition": gt["condition"],
               "found": bool(det.found and err < 0.02), "corner_err": err, "t_detect": tdet, "ocr": {}}
        quad = qt if use_gt else det.quad
        q, asp = landscape(quad, img.shape)
        k = pick_kind(asp)
        row["kind_ok"] = k == gt["kind"]
        card, _ = rectify(img, q, KINDS[k][0] / KINDS[k][1] if k else asp)
        if ocr.available():
            _, ang, _, _ = ocr.upright(enhance(card, "flat_clahe"))
            if ang == 180:
                card = cv2.rotate(card, cv2.ROTATE_180)
            for pr in presets:
                im = enhance(card, pr)
                for psm in psms:
                    row["ocr"][f"{pr}|psm{psm}"] = ocr_fields(im, gt["fields"], psm)
            for psm in psms:                           # what the tool does: keep the more confident of the two
                a, b = row["ocr"].get(f"rectified|psm{psm}"), row["ocr"].get(f"flat_clahe|psm{psm}")
                if a and b:
                    row["ocr"][f"auto (best of both)|psm{psm}"] = a if a["score"] > b["score"] else b
            if sweep:
                for clip in (1.0, 2.0, 3.0, 4.0, 8.0):
                    for tiles in (4, 8, 16):
                        im = enhance(card, "flat_clahe", clip=clip, tiles=tiles)
                        row["ocr"][f"sweep|clip{clip}|tiles{tiles}"] = ocr_fields(im, gt["fields"], psms[0])
            if raw:                                    # the unrectified photo, best of 4 rotations
                best = None
                for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
                    r = ocr_fields(img if rot is None else cv2.rotate(img, rot), gt["fields"], 11)
                    if best is None or (r["exact"], -r["cer"]) > (best["exact"], -best["cer"]):
                        best = r
                row["ocr"]["raw photo|psm11"] = best
        rows.append(row)
        print(f"  [{i + 1}/{len(items)}] {p.name:14s} {gt['condition']:7s} found={row['found']} "
              f"err={err:.3f} " + " ".join(f"{k.split('|')[0]}:{v['exact']}" for k, v in row["ocr"].items()
                                           if not k.startswith("sweep")), flush=True)
    return rows


def summary(rows):
    out = []
    n = len(rows)
    out.append(f"photos: {n}")
    out.append(f"card found (corner error < 2% of diagonal): {sum(r['found'] for r in rows)}/{n}"
               f"   median corner error {np.median([r['corner_err'] for r in rows if r['found']]) * 100:.2f}% "
               f"   card type right: {sum(r['kind_ok'] for r in rows)}/{n}"
               f"   detection time {np.mean([r['t_detect'] for r in rows]):.2f}s")
    for c in CONDS:
        rr = [r for r in rows if r["condition"] == c]
        if rr:
            out.append(f"   {c:7s} found {sum(r['found'] for r in rr)}/{len(rr)}")
    keys = list(rows[0]["ocr"]) if rows and rows[0]["ocr"] else []
    if keys:
        out.append("")
        out.append(f"{'variant':34s} {'fields exact':>13s} {'char err':>9s}   " + "  ".join(f"{c:>6s}" for c in CONDS))
        for k in keys:
            ex = sum(r["ocr"][k]["exact"] for r in rows)
            tot = sum(r["ocr"][k]["n"] for r in rows)
            cer = np.mean([r["ocr"][k]["cer"] for r in rows])
            per = []
            for c in CONDS:
                rr = [r for r in rows if r["condition"] == c]
                per.append(f"{100 * sum(r['ocr'][k]['exact'] for r in rr) / max(1, sum(r['ocr'][k]['n'] for r in rr)):5.0f}%")
            out.append(f"{k:34s} {100 * ex / tot:12.1f}% {100 * cer:8.1f}%   " + "  ".join(per))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    ap.add_argument("--psm", nargs="+", type=int, default=[6])
    ap.add_argument("--gt-corners", action="store_true", help="rectify with the true corners")
    ap.add_argument("--raw", action="store_true", help="also OCR the unrectified photo")
    ap.add_argument("--clahe-sweep", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    items = load(a.folders)[: a.limit]
    if not ocr.available():
        print("note: Tesseract not found, so only detection is scored (see tagfix/ocr.py to install it)")
    rows = run(items, a.presets, a.psm, a.gt_corners, a.raw, a.clahe_sweep)
    print()
    print(summary(rows))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
