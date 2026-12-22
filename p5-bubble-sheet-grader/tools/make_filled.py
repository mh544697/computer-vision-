#!/usr/bin/env python3
"""Simulate a class: students fill printed sheets, then the sheets are photographed.

Answers follow a simple item-response model (ability vs item difficulty, each
item with one tempting wrong option), so the item analysis has something real
to find. Marks are pen or pencil with varying neatness. A few deliberate
problems are injected: double marks, erased-and-changed answers (light
residue), faint marks, ticks instead of fills, blanks and unfilled ID digits.
Photos add paper curl, perspective, rotation (sometimes upside down), light
gradients, shadows, blur, noise and JPEG compression.

  python tools/make_filled.py --template sheet.json --n 30 --out data/class1

Writes photos/*.jpg, key.txt and truth.json (intended answers + what the grader should report).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omr.template import Template, render  # noqa: E402

PPM = 8.0


def pen_mark(img, x, y, r, rng, style, ink):
    """Draw one mark into the float sheet image at bubble (x, y) mm, radius r mm."""
    cx, cy, R = x * PPM, y * PPM, r * PPM
    k = int(R * 1.6)
    x0, y0 = int(cx) - k, int(cy) - k
    yy, xx = np.mgrid[0:2 * k + 1, 0:2 * k + 1].astype(np.float32)
    dx, dy = xx - (cx - x0), yy - (cy - y0)
    if style in ("full", "faint", "erased"):
        cover = rng.uniform(0.82, 1.0) if style != "faint" else rng.uniform(0.7, 0.95)
        ox, oy = rng.normal(0, 0.06 * R, 2)
        a = R * cover * rng.uniform(0.92, 1.08)
        b = R * cover * rng.uniform(0.92, 1.08)
        m = (((dx - ox) / a) ** 2 + ((dy - oy) / b) ** 2) <= 1
        # scribble texture: pencil strokes leave gaps
        tex = cv2.GaussianBlur(rng.normal(0, 1, m.shape).astype(np.float32), (0, 0), 1.0)
        strength = {"full": 1.0, "faint": rng.uniform(0.25, 0.4), "erased": rng.uniform(0.12, 0.22)}[style]
        alpha = m * np.clip(strength * (0.85 + 0.25 * tex), 0, 1)
    elif style == "partial":
        ang = rng.uniform(0, np.pi)
        m = ((dx ** 2 + dy ** 2) <= (0.9 * R) ** 2) & ((dx * np.cos(ang) + dy * np.sin(ang)) < rng.uniform(-0.2, 0.15) * R)
        alpha = m * 0.95
    elif style == "tick":
        alpha = np.zeros_like(dx)
        pts = np.array([[cx - x0 - 0.6 * R, cy - y0], [cx - x0 - 0.1 * R, cy - y0 + 0.5 * R],
                        [cx - x0 + 0.8 * R, cy - y0 - 0.7 * R]], np.int32)
        cv2.polylines(alpha, [pts], False, 1.0, max(2, int(0.35 * PPM)), cv2.LINE_AA)
    else:
        raise ValueError(style)
    sub = img[y0:y0 + 2 * k + 1, x0:x0 + 2 * k + 1]
    sub[:] = sub * (1 - alpha[..., None]) + np.array(ink, np.float32) * alpha[..., None]


def handwrite_digit(img, x, y, ch, rng, ink):
    f = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    org = (int((x - 2.2 + rng.normal(0, 0.3)) * PPM), int((y + 1.6) * PPM))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, ch, org, f, 0.13 * PPM, 255, max(1, int(0.25 * PPM)), cv2.LINE_AA)
    a = (m.astype(np.float32) / 255)[..., None]
    img[:] = img * (1 - a) + np.array(ink, np.float32) * a


def curl(img, rng, amp_mm=1.2):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0.3, 1.0) * amp_mm * PPM
    fx = np.sin(np.pi * yy / h * rng.uniform(0.8, 1.6) + rng.uniform(0, 3)) * a
    fy = np.sin(np.pi * xx / w * rng.uniform(0.8, 1.6) + rng.uniform(0, 3)) * a * 0.6
    return cv2.remap(img, xx + fx, yy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def photograph(sheet, rng, out_size=(1800, 2400)):
    h, w = sheet.shape[:2]
    ow, oh = out_size
    desk = np.zeros((oh, ow, 3), np.float32)
    base = np.array(rng.choice([[60, 85, 120], [45, 45, 50], [140, 130, 120], [90, 60, 40]]), np.float32)
    noise = cv2.resize(rng.normal(0, 1, (oh // 16, ow // 16)).astype(np.float32), (ow, oh))
    desk[:] = base * (1 + 0.08 * noise[..., None])
    s = rng.uniform(0.62, 0.8) * min(ow / w, oh / h)
    cw, ch = w * s, h * s
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    dst[:2, 0] *= 1 - rng.uniform(0, 0.1)  # keystone: far edge shorter
    dst += rng.normal(0, 0.015, dst.shape) * [cw, ch]
    ang = np.radians(rng.uniform(-12, 12) + (180 if rng.random() < 0.15 else 0))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = dst @ R.T + [ow / 2, oh / 2] + rng.uniform(-0.04, 0.04, 2) * [ow, oh]
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(sheet, Hm, (ow, oh), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), Hm, (ow, oh), flags=cv2.INTER_LINEAR)
    img = warped * mask[..., None] + desk * (1 - mask[..., None])
    yy, xx = np.mgrid[0:oh // 8, 0:ow // 8].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    g = np.cos(a) * xx / (ow / 8) + np.sin(a) * yy / (oh / 8)
    light = 0.72 + 0.35 * (g - g.min()) / (np.ptp(g) + 1e-6)
    if rng.random() < 0.6:  # phone / hand shadow
        blob = np.zeros_like(light)
        cv2.ellipse(blob, (int(rng.uniform(0, ow / 8)), int(rng.uniform(0, oh / 8))),
                    (int(rng.uniform(20, 60)), int(rng.uniform(30, 90))), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        light *= 1 - rng.uniform(0.25, 0.4) * cv2.GaussianBlur(blob, (0, 0), 8)
    light = cv2.resize(light, (ow, oh))
    img = img * light[..., None] * rng.uniform(0.93, 1.07, 3)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.3))
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 92))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), bool(abs(np.degrees(ang)) > 90)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--problems", type=float, default=1.0, help="scale the rate of injected problems")
    ap.add_argument("--out", type=Path, default=Path("data/class1"))
    a = ap.parse_args(argv)
    t = Template.load(a.template)
    rng = np.random.default_rng(a.seed)
    nq, no = t.n_questions, len(t.options)
    key = "".join(rng.choice(list(t.options), nq))
    diff = rng.normal(0, 1.0, nq)
    tempting = [rng.choice([o for o in t.options if o != key[q]]) for q in range(nq)]
    blank_sheet = render(t, PPM).astype(np.float32)
    (a.out / "photos").mkdir(parents=True, exist_ok=True)
    truth = {"key": key, "difficulty": diff.round(3).tolist(), "students": []}
    p = a.problems
    for s in range(a.n):
        theta = rng.normal(0, 1)
        sheet = cv2.cvtColor(blank_sheet, cv2.COLOR_GRAY2BGR) * np.array([0.97, 0.99, 1.0], np.float32)
        pencil = rng.random() < 0.5
        ink = (rng.uniform(40, 80),) * 3 if pencil else (rng.uniform(60, 110), rng.uniform(20, 50), rng.uniform(10, 30))
        sid = "".join(str(d) for d in rng.integers(0, 10, t.id_digits))
        id_expect = list(sid)
        for dg, ch in enumerate(sid):
            if rng.random() < 0.01 * p:
                id_expect[dg] = "?"  # forgot this digit
                continue
            x, y = t.id_bubbles[dg][int(ch)]
            pen_mark(sheet, x, y, t.bubble_r, rng, "full", ink)
            handwrite_digit(sheet, t.id_bubbles[dg][0][0], t.id_bubbles[0][0][1] - 5.4, ch, rng, (40, 40, 40))
        answers, expect, cats = [], [], []
        for q in range(nq):
            pc = 1 / (1 + np.exp(-1.7 * (theta - diff[q])))
            u = rng.random()
            if rng.random() < 0.03:
                ans = ""
            elif u < pc:
                ans = key[q]
            elif rng.random() < 0.5:
                ans = tempting[q]
            else:
                ans = str(rng.choice([o for o in t.options if o != key[q]]))
            cat = "answer" if ans else "blank"
            r = rng.random()
            if ans and r < 0.02 * p:
                cat = "multiple"
            elif ans and r < 0.05 * p:
                cat = "erased"
            elif ans and r < 0.065 * p:
                cat = "faint"
            elif ans and r < 0.075 * p:
                cat = "tick"
            if ans:
                xs = t.questions[q]
                oi = t.options.index(ans)
                if cat == "multiple":
                    other = int(rng.choice([k for k in range(no) if k != oi]))
                    pen_mark(sheet, *xs[other], t.bubble_r, rng, "full", ink)
                if cat == "erased":
                    other = int(rng.choice([k for k in range(no) if k != oi]))
                    pen_mark(sheet, *xs[other], t.bubble_r, rng, "erased", ink)
                style = {"faint": "faint", "tick": "tick"}.get(cat, "full")
                if cat == "answer" and rng.random() < 0.03 * p:
                    style = "partial"
                if style == "partial":
                    cat = "partial"
                pen_mark(sheet, *xs[oi], t.bubble_r, rng, style, ink)
            answers.append(ans)
            # what a careful human marker would record
            expect.append({"answer": ans, "erased": ans, "blank": "", "multiple": "*",
                           "faint": "?", "tick": "?", "partial": "?"}[cat])
            cats.append(cat)
        sheet = curl(np.clip(sheet, 0, 255), rng)
        photo, upside = photograph(sheet, rng)
        name = f"sheet_{s:03d}.jpg"
        cv2.imwrite(str(a.out / "photos" / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth["students"].append({"file": name, "student_id": "".join(id_expect), "ability": round(float(theta), 3),
                                  "intended": answers, "expected": expect, "category": cats,
                                  "upside_down": upside, "pencil": bool(pencil)})
    (a.out / "key.txt").write_text(key + "\n")
    (a.out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {a.n} sheet photos to {a.out}/photos (key in key.txt)")


if __name__ == "__main__":
    main()
