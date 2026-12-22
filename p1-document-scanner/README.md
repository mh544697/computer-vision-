# Automatic Document & ID Scanner

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 1**

Turns a phone photo of a page or ID card taken at an angle into a flat, clean "scanned" image, the problem CamScanner solves. It also batch-processes a folder of photos into one **searchable PDF** (OCR text layer, English and/or Arabic).

![pipeline](docs/pipeline.jpg)
*A thumb holds the page and hides a corner; the corner is still placed where the two page edges meet.*

## What's implemented

| Brief requirement | Where |
|---|---|
| Canny edges → contour/corner detection → 4 page corners | `scanner/detect.py` (`_contour_candidates`) |
| Homography → `warpPerspective` | `scanner/geometry.py`, homography written from scratch (normalised DLT + SVD), checked against OpenCV in the tests |
| Adaptive threshold for a clean scanned look | `scanner/enhance.py` (`bw` mode) |
| **Stretch:** auto-detect corners with no clicks (Hough-line intersections) | `_hough_candidates`: every pair of near-parallel Hough lines × every pair of the other direction → intersections. This is what survives a thumb over a corner |
| **Stretch:** batch a folder of photos into a searchable PDF | `scan.py --folder ... --pdf ...` (Tesseract) |
| Extra: sub-pixel corner refinement | `_refine`: RANSAC line fit to the outline pixels on each side, at up to 2400 px |
| Extra: verification and a confidence score | every proposal must have edge evidence on all four sides. An empty desk returns "none" instead of a made-up page |
| Extra: shadow / uneven-light removal | `flatten_illumination` (divide by estimated paper brightness) |
| Extra: manual corner fix-up | `scan.py --manual` (drag the corners; needs a screen) |
| Extra: measurable accuracy | `tools/make_synthetic.py` + `evaluate.py` |

## Quick start

```bash
pip install -r requirements.txt
# optional, for the searchable PDF:  sudo apt install tesseract-ocr tesseract-ocr-ara   (Windows: UB-Mannheim installer)

python scan.py photo.jpg                               # -> out/photo_scan.png
python scan.py --folder my_photos/ --pdf notes.pdf     # batch + searchable PDF
python scan.py --folder my_photos/ --pdf notes.pdf --lang ara+eng   # Arabic textbook pages
python scan.py card.jpg --aspect id1 --mode color      # ID card, keep its colours
python scan.py page.jpg --manual                       # drag corners yourself (needs a screen)
python scan.py --folder my_photos/ --debug             # also saves *_detect.jpg with the found outline
```

Options: `--mode bw|gray|color|none`, `--aspect auto|a4|letter|a5|id1`, `--max-side 2200`, `--no-ocr`, `--keep-unfound`.

**Batch behaviour.** Every photo gets a line with the method used and a confidence (edge support of the weakest side, 0–1). Below 0.6 it says "check it". If no outline is found, the whole photo is kept as the scan, which is right for a close-up where the page fills the frame. That photo is left out of the PDF unless you add `--keep-unfound`, and it is listed at the end. Unreadable files are skipped. The scanner never opens a window by itself: `--manual` only works with a screen, and on a server or Colab it stops with a clear message instead of crashing.

Which mode to use: **bw** for text pages (default), **gray** when the page has pencil or highlighter, **color** for ID cards, coloured slides and photos. `color` only removes slow light fall-off, so a card's coloured header and portrait stay intact.

## How it works

1. **Downscale** to 1000 px (faster and less noisy), grey and blur.
2. **Close away the text** with a 9×9 morphological closing (×3), so only the page outline produces edges.
3. **Edge maps:** auto-threshold Canny on grey, plus a *colour Canny* that uses the strongest gradient over the L, a, b channels. Grey alone misses a cream page on a beige desk, or a red card header on a dark table.
4. **Propose** quadrilaterals four ways:
   - **Contours:** convex hull → `approxPolyDP` with growing ε until 4 vertices; the 3 largest distinct ones.
   - **Hough:** merged `HoughLinesP` lines are split into two orientation groups, and every pair from one group is combined with every pair from the other. The 2 best-supported quads are kept. This is the stretch goal, and it still works when a thumb or a fold breaks the outline.
   - **Background colour:** the desk colour is sampled on the photo border, then everything far from it is segmented.
   - **Otsu** on brightness.

   A proposal must be convex, at least 8% of the frame, have every angle between 40° and 140°, and must not run along the photo's own border.
5. **Refine each proposal** at up to 2400 px. In a band around each side, fit a line to the outline pixels with RANSAC, then intersect neighbouring lines. RANSAC rather than least squares, because the band can contain a second parallel edge (a header band, a table border). The 10% of each side nearest the corners is ignored, so rounded card corners and a thumb don't matter.
6. **Verify.** For each refined quad, measure the share of each side that lies on edge pixels. The quad whose weakest side is best supported wins; among about equally good ones, the largest wins, because a page's outline encloses its inner edges. A slightly larger quad that contains the winner, shares two corners with it and still has edges on all four sides replaces it: that is a card whose coloured header edge out-scored its real top edge. If even the best quad's weakest side is below 0.35, the answer is **"none"** rather than a guess.
7. **Rectify:** our DLT homography maps TL, TR, BR, BL to a rectangle sized from the longest measured edges (or a fixed A4 / ID-1 aspect), then `warpPerspective` with cubic interpolation.
8. **Enhance:** dilate and median-blur to estimate the paper's brightness everywhere, divide it out (shadows disappear), then Gaussian adaptive threshold (block size ≈ page width/40, C = 12).

## Results

Measured with `evaluate.py` on synthetic phone photos (`tools/make_synthetic.py`). Each one is a page or a **SPECIMEN** student card rendered from scratch, warped by a random homography (±22° rotation, up to 16% keystone) onto wood, fabric, dark, grey or light desks. A gradient, a hand/phone shadow blob, blur, sensor noise and JPEG compression are added on top. Optionally a **thumb covers one corner**, and **empty-desk** photos test that no page is invented. Ground-truth corners are exact, so accuracy is measured rather than eyeballed.

**Final test set** (seed 4242: 200 documents + 30 empty desks, generated after all tuning was finished):

| Photos | Correct (every corner within 1% of the diagonal) |
|---|---|
| Pages | **100 / 100** |
| Pages with a thumb over a corner | **48 / 48** |
| ID cards | **36 / 37** |
| ID cards with a thumb over a corner | **13 / 15** |
| **All documents** | **197 / 200 (98.5%)** |
| Empty desk correctly reported as "no document" | **30 / 30** |

The median worst-corner error is 2.4 px before refinement and **0.64 px** after. A 12 MP photo takes about 0.3 s to detect on 2 CPU cores. Per-image results: `docs/eval_final230.csv`.

**Before / after this revision** (same final test set): the first version, which only cross-checked one contour, got 181/200 documents (90.5%). It handled a thumb over a page corner 39/48 times, and it invented a page on 4 of the 30 empty desks. It also opened a window when no page was found, which aborts the whole batch on a machine without a screen.

Development sets used while tuning (seeds 381, 2026 and 777; 290 photos) end at 40/40, 99/100 and 146/150.

Reproduce:
```bash
python tools/make_synthetic.py --n 200 --seed 4242 --thumb 0.25 --empty 30 --out data/final
python evaluate.py data/final --csv docs/eval_final230.csv
python -m pytest -q tests
```

### Known limitations (worth discussing in the report)
- **Card header the same colour as the desk** (a blue band on navy fabric, grey on grey). This is the last remaining failure type: the box can stop at the band's inner edge. It covers all 3 misses above.
- **White card on a near-white desk.** The outline is a step of about 15 grey levels and vanishes in every edge map. Real scanner apps also tell you to use a contrasting background. Kept as a strict `xfail` test.
- **Page cut off by, or filling, the frame.** Quads that run along the photo border are rejected on purpose, so the whole photo is kept (see `--keep-unfound`). If the page really is cut off, use `--manual`.
- **Curled pages / book spreads.** A homography assumes a flat plane, so curvature stays curved (dewarping is beyond Tier 1).

## Collecting the real dataset (brief: 30–50 photos)
Shoot pages and ID-style cards at varied angles (0–45° tilt), distances, lighting (window, lamp, phone shadow) and desks (dark, wood, light, patterned). Include a few hard ones on purpose. Label corners for ~10 of them (any annotation tool, or click them in `--manual` and log the output) so you can report accuracy on real photos next to the synthetic numbers. Never commit real people's ID cards to a public repo: use your own card with the numbers covered, or the SPECIMEN cards from the generator.

## Project layout
```
scan.py                 CLI (single / batch / PDF / manual)
evaluate.py             corner accuracy + rectification NCC on a labelled set
scanner/geometry.py     corner ordering, DLT homography, output size, warp, quad checks
scanner/detect.py       edge maps, contour / Hough / background / Otsu proposals, RANSAC refinement, verification
scanner/enhance.py      illumination flattening, bw / gray / color modes
scanner/pdf.py          searchable (Tesseract) or image-only PDF
tools/make_synthetic.py synthetic photos with exact ground-truth corners (--thumb, --empty)
tools/pipeline_figure.py the 5-panel figure above, for any photo
tests/                  pytest suite (geometry, detection, thumb, empty desk, 12 MP, CLI without a screen)
samples/                example photos (incl. a thumb over a corner) and their scans + PDF
docs/                   pipeline figure, final evaluation (CSV + summary)
```
