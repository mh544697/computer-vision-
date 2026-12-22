"""Answer-sheet layout: generated once, saved as JSON, used by both the printer and the grader.

All coordinates are in millimetres on an A4 page (210 x 297 mm), origin top-left.
Four square fiducials sit in the corners. The top-left one is hollow, so the
grader can tell which way up the sheet was photographed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_MM = (210.0, 297.0)
MARKER_MM = 10.0
MARKER_CENTRES = [(17.0, 17.0), (193.0, 17.0), (193.0, 280.0), (17.0, 280.0)]  # TL, TR, BR, BL


@dataclass
class Template:
    title: str
    n_questions: int
    options: str
    id_digits: int
    bubble_r: float
    questions: list = field(default_factory=list)     # [[(x, y) per option] per question]
    id_bubbles: list = field(default_factory=list)    # [[(x, y) for 0..9] per digit]
    page_mm: tuple = PAGE_MM
    markers: list = field(default_factory=lambda: [list(c) for c in MARKER_CENTRES])
    marker_mm: float = MARKER_MM

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        return Template(**d)

    def all_bubbles(self):
        """(kind, index, option/digit, x, y) for every bubble."""
        out = []
        for q, opts in enumerate(self.questions):
            for o, (x, y) in enumerate(opts):
                out.append(("q", q, o, x, y))
        for d, col in enumerate(self.id_bubbles):
            for v, (x, y) in enumerate(col):
                out.append(("id", d, v, x, y))
        return out


def make_layout(title="CSE381 Quiz", n_questions=40, options="ABCDE", id_digits=6, bubble_r=2.6) -> Template:
    t = Template(title, n_questions, options, id_digits, bubble_r)
    # student ID block, top right: one column per digit, rows 0..9
    x0, y0, dx, dy = 118.0, 44.0, 9.0, 6.6
    t.id_bubbles = [[(x0 + d * dx, y0 + v * dy) for v in range(10)] for d in range(id_digits)]
    # questions: up to 3 columns of 20 rows
    rows = 20
    n_cols = int(np.ceil(n_questions / rows))
    col_w = 186.0 / 3
    for q in range(n_questions):
        c, r = divmod(q, rows)
        cx = 12.0 + c * col_w + (3 - n_cols) * col_w / 2 + 14.0
        cy = 122.0 + r * 7.8
        t.questions.append([(cx + k * 8.4, cy) for k in range(len(options))])
    return t


def _font(px, bold=False):
    for n in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
              "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(n, px)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


def render(t: Template, ppm=8.0) -> np.ndarray:
    """Render the blank sheet as a greyscale image at `ppm` pixels per mm."""
    W, H = int(t.page_mm[0] * ppm), int(t.page_mm[1] * ppm)
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    P = lambda x, y: (x * ppm, y * ppm)  # noqa: E731
    half = t.marker_mm / 2
    for i, (mx, my) in enumerate(t.markers):
        d.rectangle([P(mx - half, my - half), P(mx + half, my + half)], fill=0)
        if i == 0:  # hollow top-left marker = orientation key
            d.rectangle([P(mx - half / 2.2, my - half / 2.2), P(mx + half / 2.2, my + half / 2.2)], fill=255)
    d.text(P(30, 11), t.title, font=_font(int(7 * ppm), True), fill=0)
    d.text(P(30, 22), "Fill ONE bubble per question completely with a dark pen or pencil. Erase cleanly.",
           font=_font(int(2.8 * ppm)), fill=40)
    d.text(P(16, 40), "Name:", font=_font(int(4 * ppm)), fill=0)
    d.line([P(31, 45), P(100, 45)], fill=0, width=int(0.3 * ppm))
    d.text(P(16, 55), "Section:", font=_font(int(4 * ppm)), fill=0)
    d.line([P(36, 60), P(100, 60)], fill=0, width=int(0.3 * ppm))
    d.text(P(16, 72), "Example:  wrong", font=_font(int(3 * ppm)), fill=60)
    r = t.bubble_r
    for k, (ex, style) in enumerate(((52, "tick"), (60, "cross"), (78, "full"))):
        d.ellipse([P(ex - r, 74 - r), P(ex + r, 74 + r)], outline=0, width=max(1, int(0.25 * ppm)))
        if style == "tick":
            d.line([P(ex - 1.5, 74), P(ex - 0.3, 75.5), P(ex + 1.8, 72.2)], fill=0, width=int(0.4 * ppm))
        elif style == "cross":
            d.line([P(ex - 1.5, 72.5), P(ex + 1.5, 75.5)], fill=0, width=int(0.4 * ppm))
            d.line([P(ex - 1.5, 75.5), P(ex + 1.5, 72.5)], fill=0, width=int(0.4 * ppm))
        else:
            d.ellipse([P(ex - r, 74 - r), P(ex + r, 74 + r)], fill=0)
    d.text(P(67, 72), "right:", font=_font(int(3 * ppm)), fill=60)
    # student ID
    if t.id_bubbles:
        x0, y0 = t.id_bubbles[0][0]
        d.text(P(x0 - 4, y0 - 12), "Student ID", font=_font(int(3.6 * ppm), True), fill=0)
        for dg, col in enumerate(t.id_bubbles):
            bx = col[0][0]
            d.rectangle([P(bx - 3.5, y0 - 7.5), P(bx + 3.5, y0 - 3.0)], outline=0, width=max(1, int(0.2 * ppm)))
            for v, (x, y) in enumerate(col):
                d.ellipse([P(x - r, y - r), P(x + r, y + r)], outline=0, width=max(1, int(0.22 * ppm)))
                d.text(P(x - 0.9, y - 1.6), str(v), font=_font(int(2.6 * ppm)), fill=110)
    # questions
    fq = _font(int(3.2 * ppm), True)
    fo = _font(int(2.6 * ppm))
    for q, opts in enumerate(t.questions):
        x, y = opts[0]
        d.text(P(x - 11, y - 2.0), f"{q + 1:>2d}", font=fq, fill=0)
        for o, (x, y) in enumerate(opts):
            d.ellipse([P(x - r, y - r), P(x + r, y + r)], outline=0, width=max(1, int(0.22 * ppm)))
            d.text(P(x - 0.9, y - 1.6), t.options[o], font=fo, fill=110)
    d.text(P(16, 286), "Do not write outside the boxes.  Do not fold.", font=_font(int(2.6 * ppm)), fill=90)
    return np.array(im)
