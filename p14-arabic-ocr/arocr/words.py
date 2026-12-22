"""From letters to words: synthetic word images, connected-component segmentation, lexicon decoding.

Scope: words written as separate letters (as on AHCD's forms, a child's handwriting worksheet or
a form with letter boxes), right to left. Real cursive Arabic joins most letters and needs a
sequence model (CRNN + CTC); that is outside this project's scope and said so in the README.

Segmentation (classical, Week 14): binarise -> connected components -> drop specks -> group
components that overlap horizontally (a letter's dots sit above or below its body, so they
share its columns) -> order the groups right to left -> normalise each like a training glyph.

Decoding: per-letter probabilities from the classifier; "raw" takes each letter's top class,
"lexicon" picks the dictionary word of the same length with the highest summed log-probability.
"""
from __future__ import annotations

import cv2
import numpy as np

from .data import CLASSES, INDEX_OF_GLYPH, normalise

# Everyday words using only the 28 letters (no hamza forms, teh marbuta or alef maqsura).
LEXICON = ["باب", "بيت", "قلم", "كتاب", "شمس", "قمر", "بحر", "نهر", "جبل", "ورد", "سمك", "خبز", "لبن", "عسل", "ملح",
           "سكر", "كرسي", "مكتب", "ولد", "بنت", "عين", "قلب", "شجر", "زهر", "ثلج", "مطر", "ريح", "نار", "حديد", "ذهب",
           "صديق", "طالب", "معلم", "نيل", "مصر", "دمياط", "سوهاج", "طنطا", "قنا", "اسوان", "زيت", "تمر", "عنب", "تفاح",
           "موز", "خيار", "جزر", "فول", "عدس", "ارز", "شاي", "حليب", "ماء", "غزال", "ظبي", "ضوء", "صوت", "فصل", "درس",
           "علم", "لون", "حرف", "كلمة", "يوم", "شهر", "سنة", "ليل", "نهار", "صباح", "مساء", "طريق", "شارع", "مدينة",
           "قرية", "حقل", "زرع", "ثمر", "غيم", "برق", "رعد"]
LEXICON = [w for w in dict.fromkeys(LEXICON) if all(ch in INDEX_OF_GLYPH for ch in w)]


def word_labels(word):
    return [INDEX_OF_GLYPH[ch] for ch in word]


def _ink_crop(g):
    ys, xs = np.nonzero(g > 60)
    if len(xs) == 0:
        return g
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render_word(word, pools, rng, height=48, gap=(4, 12), jitter=3, noise=4.0, tight=False):
    """A word image (white ink on black) from one random sample per letter, placed right to left.

    pools: {class index: array of glyph images (white on black)} (use the *test* set).
    Returns (image, letter labels, x-ranges of each letter as placed)."""
    labels = word_labels(word)
    crops = []
    for c in labels:
        g = np.asarray(pools[c][rng.integers(len(pools[c]))])
        s = rng.uniform(0.85, 1.05) * height / g.shape[0]     # one scale for the 32 px cell: relative sizes kept
        crops.append(_ink_crop(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)))
    gaps = [int(rng.integers(gap[0], gap[1] + 1)) - (int(rng.integers(3, 8)) if tight else 0) for _ in crops]
    width = sum(c.shape[1] for c in crops) + sum(gaps) + 2 * 16
    H = int(height * 1.8)
    canvas = np.zeros((H, width), np.float32)
    x = width - 16                                          # right to left
    spans = []
    for c, gp in zip(crops, gaps):
        h, w = c.shape
        x0 = x - w
        y0 = int(np.clip(H / 2 - h / 2 + rng.integers(-jitter, jitter + 1), 0, H - h))
        canvas[y0:y0 + h, x0:x0 + w] = np.maximum(canvas[y0:y0 + h, x0:x0 + w], c)
        spans.append((x0, x0 + w))
        x = x0 - gp
    canvas = canvas + rng.normal(0, noise, canvas.shape)
    return np.clip(canvas, 0, 255).astype(np.uint8), labels, spans


def binarise(img, ink_is_dark=None):
    """-> uint8 0/255, white ink. Detects dark ink on light paper (photos) and inverts it."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if ink_is_dark is None:
        ink_is_dark = np.median(g) > 127
    if ink_is_dark:
        g = 255 - g
    if g.shape[0] > 200:                                    # photos: uneven light -> adaptive threshold
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -10)
    else:
        _, bw = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw, g


def segment(img, min_area_frac=0.02, overlap=0.4, ink_is_dark=None):
    """-> list of (x0, x1, glyph image white-on-black) right to left."""
    bw, g = binarise(img, ink_is_dark)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return []
    # specks: tiny relative to the typical stroke. Not relative to the image: a letter's dots are tiny
    # in a wide word image, and the dots are what tell beh, teh and theh apart.
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas[areas >= 4]
    area_min = max(4, min_area_frac * (np.median(big) if len(big) else 4))
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= area_min]
    parent = {i: i for i in comps}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a in comps:
        for b in comps:
            if a >= b:
                continue
            xa0, xa1 = st[a, cv2.CC_STAT_LEFT], st[a, cv2.CC_STAT_LEFT] + st[a, cv2.CC_STAT_WIDTH]
            xb0, xb1 = st[b, cv2.CC_STAT_LEFT], st[b, cv2.CC_STAT_LEFT] + st[b, cv2.CC_STAT_WIDTH]
            ov = min(xa1, xb1) - max(xa0, xb0)
            if ov > overlap * min(xa1 - xa0, xb1 - xb0):
                parent[find(a)] = find(b)
    groups = {}
    for i in comps:
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        m = np.isin(lab, members)
        ys, xs = np.nonzero(m)
        glyph = np.where(m, g, 0)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append((int(xs.min()), int(xs.max()) + 1, glyph))
    return sorted(out, key=lambda t: -t[1])                 # right to left


def decode(prob, lexicon=LEXICON):
    """prob (L, 28) -> (raw string, lexicon string or None, lexicon score)."""
    raw = "".join(CLASSES_GLYPHS[i] for i in prob.argmax(1))
    cands = [w for w in lexicon if len(w) == len(prob)]
    if not cands:
        return raw, None, None
    lp = np.log(np.clip(prob, 1e-9, 1))
    scores = [sum(lp[k, INDEX_OF_GLYPH[ch]] for k, ch in enumerate(w)) for w in cands]
    j = int(np.argmax(scores))
    return raw, cands[j], float(scores[j])


def glyphs_for_classifier(segments, size=64):
    return np.stack([normalise(gl, size) for _, _, gl in segments]) if segments else np.zeros((0, size, size), np.uint8)


from .data import GLYPH  # noqa: E402

CLASSES_GLYPHS = [GLYPH[c] for c in CLASSES]
