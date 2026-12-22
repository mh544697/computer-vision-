# Pilgrim ID & Luggage-Tag Rectifier

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 2, Project 9**

Takes a phone photo of an ID card or a luggage tag shot outdoors under harsh, uneven light (a Hajj/Umrah crowd-logistics scenario: blinding sun, hard shadows, glare off the laminate). It finds the card, flattens it with a homography, removes the shadow and the colour cast, and reads the printed fields with Tesseract OCR.

![pipeline](docs/pipeline.jpg)
*A luggage tag half in a hard, blue-ish shadow. The outline is found despite the shadow edge crossing it, and the card is flattened to its real 110 × 64 mm shape. The "readable" output removes the shadow.*

## What's implemented

| Brief requirement | Where |
|---|---|
| Homography rectification (as in Project 1) | `tagfix/detect.py` finds the outline, `tagfix/geometry.py` warps it flat |
| White balance | `tagfix/light.py`: gray-world, white-patch, and the card's own paper as the white reference |
| Local contrast enhancement (CLAHE) | `tagfix/light.py`: CLAHE on the L channel of Lab, with a clip-limit × tile-grid sweep |
| Fix harsh sun/shadow before OCR | **illumination flattening**: estimate the light falling on each part of the card, per colour channel, and divide it out. Shadows *and* their blue cast both go |
| **Stretch:** off-the-shelf OCR + character accuracy | `tagfix/ocr.py` (Tesseract): character error rate and exact-field rate of every printed field, for every variant |
| Extra: shadow-proof card detection | quads from closed outlines **and** from LSD line segments. Each is scored by a sign-consistent edge test and by whether its *real* shape matches a card |
| Extra: the card's real shape from one photo | Zhang & He's method gives the focal length and the true width/height from the perspective, so an ID-1 card (85.6 × 54 mm) is told apart from a 110 × 64 mm tag automatically |
| Extra: upside-down cards | OCR reads both orientations and keeps the more confident one |
| Extra: measurable accuracy | `tools/make_tags.py` renders cards under 5 lighting conditions with exact ground truth, and `evaluate.py` scores every stage. `tools/real_card_eval.py` scores real photos of a card with known text |

## Quick start

```bash
pip install -r requirements.txt

python rectify_tags.py --folder samples/photos -o out          # outline, natural, readable, json
python rectify_tags.py --folder samples/photos -o out --ocr    # + read the text (needs Tesseract)
python rectify_tags.py photo.jpg --kind tag                    # force the shape (id / tag / any)
python rectify_tags.py photo.jpg --corners "412,310;1180,355;1140,820;380,760"   # if detection fails
python -m pytest -q tests
```

Outputs per photo: `_detect.jpg` (the outline found), `_natural.jpg` (flat card, colours kept: paper white balance + CLAHE), `_readable.png` (flat card, shadows and colour casts removed), and `.json` with the corners, real shape, card type and confidence. With `--ocr` you also get `_text.txt`.

**OCR is optional.** Everything except reading the text works without it. To install Tesseract:
- **Windows:** the UB Mannheim installer (github.com/UB-Mannheim/tesseract/wiki), then `pip install pytesseract`. If `tesseract.exe` is not on PATH, set `TESSERACT_CMD` to its full path.
- **Ubuntu:** `sudo apt install tesseract-ocr`
- **macOS:** `brew install tesseract`

**Shooting tips:**
- Fill most of the frame with the card.
- Put it on something that contrasts with it: a dark bag or the pavement, not white cloth.
- Shoot within about 35° of straight down.
- If you send the photos over WhatsApp, send them as *Document* so they are not shrunk.

## How it works

1. **Find the card.** The main enemy is a hard shadow: its edge is as straight and strong as the card's own, and an outline-following method then finds two quads (the sunlit part and the shadowed part). So candidates come from two sources:
   - closed outlines in several edge maps (grey, colour, a low-threshold one for faint edges);
   - **LSD line segments** (Grompone von Gioi et al.), merged into long lines. Two near-parallel pairs that cross make a quad, so the card's four sides form a candidate whatever crosses the card in between.

   Each quad is scored on its weakest side. A side counts only where there is a clear brightness step *across* it, in the same direction all along. Random texture (asphalt, fabric weave) gives steps both ways, and a card edge does not. The score is also multiplied by a shape prior: does the quad's real shape match a card? Among equally good quads the largest wins, and a larger card-shaped quad that *contains* the winner takes over. The photo box and the sunlit half of a card are quads too, but they lie inside the card. A winner whose shape is far from any card is reported as "not found" instead of being flattened.

   Finally each side is re-fitted at full resolution. The fit uses the strongest step within 3 working pixels of the coarse outline (about ±5 px on a 1600 px photo), then a robust (Huber) line fit, and the corners are the intersections of neighbouring sides.
2. **Real shape.** From the four corners, Zhang & He (2007) recover the focal length (assuming square pixels and a centred principal point) and the real width/height of the rectangle. If that is within 10% of ID-1 (1.585) or the tag (1.72), the exact shape is used. With `--kind any` the estimate is kept.
3. **Rectify.** `getPerspectiveTransform` + `warpPerspective` (cubic) to 1000 px wide, with the long side on top. OCR later decides between 0° and 180°.
4. **Light.**
   - *White balance* is global: one gain per channel. Its reference is the card's own paper (bright, unsaturated, unclipped pixels), the gray-world average, or the white-patch 99th percentile.
   - *Illumination flattening* treats the paper as the card's *upper envelope*:
     - a grey **closing** wider than any stroke (3.5% of the card width) removes the print;
     - a **median** removes what remains, keeping the shadow edge where it is;
     - a light blur follows;
     - each colour channel is divided by this estimate, so a 5× darker, blue shadow and a warm sunlit half both come out neutral white.
   - *CLAHE* (clip 2, 8 × 8 tiles) runs on the L channel of Lab.
5. **OCR.** Tesseract (LSTM engine, page mode 11 "sparse text", which suits a card's columns of fields). The tool reads both the flattened card and the plain rectified card, and keeps the reading Tesseract is more confident about (mean confidence × characters read).

## Results

`tools/make_tags.py` renders made-up pilgrim ID cards (85.6 × 54 mm) and luggage tags (110 × 64 mm) with a name, nationality, passport, flight, route, group, camp and tag number.
- **Scenes:** each card is placed at a random 3D pose (any rotation, up to 35° tilt) on pavement, sand, tiles, suitcase fabric or pale marble.
- **Light:** five conditions, applied in linear light:
  - *even*
  - *sun*: overexposed, the white paper clips, warm cast
  - *shadow*: a hard-edged wall or pole shadow, 4–8× darker and blue (lit by the sky)
  - *glare*: a clipped specular reflection, often over print
  - *mixed*: all of the above
- **Camera:** noise, blur and JPEG are added.

Every number below is on **60 held-out photos** (12 per condition, seed 2601). Nothing was tuned on them: the tuning used a separate 40-photo development set.

**Finding the card:**

| | even | sun | shadow | glare | mixed | all |
|---|---|---|---|---|---|---|
| Card found (largest corner error < 2% of the card diagonal) | 12/12 | 9/12 | 11/12 | 12/12 | 10/12 | **54/60** |

- **Found cards are accurate:** the median corner error is 0.15% of the diagonal, about 1–2 px.
- **Card type:** ID card vs tag was right in 53/60, from the estimated real shape.
- **Speed:** detection takes 0.23 s per photo.
- **The misses:**
  - 3 of the 6 are full sun: two white cards on pale marble and one tag on fabric. The overexposed card and floor both clip to white, so the edge is not there to find.
  - The rest are two *mixed* shots on asphalt and one shot on tiles at the maximum 35° tilt.

On the development set, each detection idea added up: 12/40 → 25/40 → 38/40.
- **12/40:** the first version (Hough lines, all edges counted). It picked the photo box or half of a shadowed card.
- **25/40:** added the sign-consistent edge test, the shape prior, and a narrow refinement search (about ±5 px). A ±24 px search had locked onto the header band.
- **38/40:** added LSD segments in place of Hough, and the containment rule.

**Reading the five printed fields** (Tesseract, the outline *detected*, not given):

![OCR by condition](docs/ocr_by_condition.png)

| Variant (all after the same detection) | Fields exact | Char error | even | sun | shadow | glare | mixed |
|---|---|---|---|---|---|---|---|
| Raw photo, no rectification (best of 4 rotations) | 4.3% | 65.4% | 0% | 10% | 8% | 3% | 0% |
| Rectified only | 58.7% | 24.6% | 100% | 82% | 27% | 62% | 23% |
| + gray-world white balance + CLAHE | 63.0% | 20.1% | 97% | 72% | 47% | 68% | 32% |
| + white-patch white balance + CLAHE | 61.7% | 21.1% | 98% | 72% | 38% | 68% | 32% |
| + paper white balance + CLAHE (the brief's pipeline) | 62.0% | 20.8% | 97% | 72% | 43% | 70% | 28% |
| + illumination flattening | 79.3% | 9.6% | 100% | 73% | 98% | 65% | 60% |
| + illumination flattening + CLAHE (*readable*) | 81.3% | 8.2% | 100% | 75% | 93% | 68% | 70% |
| + flattening + CLAHE + adaptive threshold | 79.0% | 7.4% | 90% | 72% | 90% | 73% | 70% |
| **Tool's choice**: the more confident of *rectified* and *readable* | **81.3%** | **8.1%** | 100% | 75% | 93% | 68% | 70% |

300 fields (60 photos × 5). "Char error" is the character error rate of each field's best match in the OCR text, averaged. Paper white balance alone does nothing for OCR (58.7%), because Tesseract works on grey levels. In full sun, nothing beats the plain rectified card (82%): the print that survives the clipping is already high-contrast, and the corrections only add noise. Full logs: `docs/eval_heldout.txt`; the raw-photo run is in `docs/eval_heldout_psm6_with_raw_baseline.txt`.

What this shows:
- **Rectification is the first big step.** Tesseract cannot read a tilted, rotated card in a photo (4% of fields). Flattening it gets 59%.
- **The brief's white balance + CLAHE barely helps under harsh light** (59% → 62–63%). One gain per channel cannot fix two light sources at once: a warm sunlit half and a blue shadowed half need opposite corrections. Gray-world, white-patch and paper white balance all land within 1.5 points of each other.
- **Illumination flattening** fixes it, because it corrects the light *locally*. Fields in the shadow condition go from 27% to 93%. CLAHE on top adds a few points, and binarising afterwards gives no further gain.
- **What remains is glare.** A clipped reflection destroys the print under it, and no correction can bring back pixels that are pure white in every channel.

**Hyperparameters** (development set, flattening + CLAHE):

| Blur in the light estimate (σ, kernel k = 3.5% of card width) | k/3 | k/6 | **k/12** | none |
|---|---|---|---|---|
| Fields exact, shadow + mixed photos | 59% | 82% | **89%** | 86% |

A wide blur smears the shadow edge, and dividing by a smeared edge leaves a bright/dark halo along it, right through the words it crosses. This was the largest single gain in the project.

**CLAHE clip limit × tile grid** (development set, flattening + CLAHE, Tesseract page mode 6, fields exact):

| clip \ tiles | 4 × 4 | 8 × 8 | 16 × 16 |
|---|---|---|---|
| 1 | 80.0% | 80.5% | 82.0% |
| **2** | 81.5% | **80.0%** | 80.5% |
| 3 | 76.0% | 76.5% | 78.5% |
| 4 | 77.0% | 74.5% | 79.5% |
| 8 | 65.0% | 66.5% | 64.0% |

- **Clip ≤ 2 is a plateau.** Differences of 1–4 fields out of 200 are noise.
- **From clip 3 on it gets worse:** CLAHE amplifies the paper grain and what is left of the shadow edge. At clip 8, shadow photos drop to 40–48%.
- **The default** (clip 2, 8 × 8 tiles) sits on the plateau, so it was kept.

## Real photos

Twenty-one phone photos of the back of a real MSA student card. The back carries printed rules and no personal data. The photos were taken indoors on a shiny white cloth and sent over WhatsApp (960 × 1280). Its ten printed lines are the ground truth (`tools/msa_card_lines.json`).

![real card](docs/real_card.jpg)
*The card was photographed upside down. It is found, flattened to ID-1 shape, and turned upright by the OCR check.*

- **Card found in 9 of 21.** One of the 9 is wrong: it took part of a notebook page lying next to the card. A white card on shiny white satin is the hard case described above. Its edges barely show, and the folds of the cloth are strong straight lines. Two other photos used to get a wrong outline (a strip of cloth); the shape check now reports them as "not found" instead.
- **OCR, over the 9 photos where a card was found:**

| Variant | Mean char error | Lines read exactly |
|---|---|---|
| Raw photo (best of 4 rotations) | 68.7% | 0 / 90 |
| Rectified | 27.0% | 33 / 90 |
| Paper white balance + CLAHE | 24.5% | 19 / 90 |
| Flattening + CLAHE | 26.3% | 27 / 90 |
| **Tool's choice** (more confident of rectified / flattened) | **19.8%** | **38 / 90** |

These cards are evenly lit but worn. Flattening and CLAHE help some photos and hurt others:
- **Helped:** a photo where the card is darker at one end went from 0 to 5 lines read exactly.
- **Hurt:** a clean, evenly lit one went from 8 to 2, because the corrections lift the grain and dirt.

That is why the tool reads both versions and keeps the reading Tesseract is more confident about. On the synthetic set that costs nothing (81.3% either way). Here it gives the lowest error and the most exact lines. Lines are long (up to 80 characters), so one wrong character makes a line inexact. The error rate is the better measure here.

## Known limitations
- **Glare** destroys the print under it. Tilt the card or the phone a little so the reflection moves off the text.
- **White on white:** a white card on white cloth or sand in full sun has almost no visible edge. Use a contrasting surface, or `--corners`.
- **Coloured areas** (a header band) are pushed towards white by the flattening. That is the classic Retinex ambiguity: a large coloured area looks like coloured light. The *natural* output keeps the colours.
- **Small print needs pixels.** Phone photos sent over WhatsApp are shrunk to 960 × 1280, and a card that fills only a third of that leaves 2 mm print about 8 px tall, below what Tesseract reads reliably.
- **Synthetic numbers.** The lighting model is simple (one sun, one sky colour, Gaussian glare). The brief asks for self-captured photos under harsh outdoor light. Shoot 20–30 ID/tag photos at midday with shadows across them, and report them with `tools/real_card_eval.py` next to the numbers above.

## Reproduce
```bash
python tools/make_tags.py --n 40 --seed 101 --out data/dev
python tools/make_tags.py --n 60 --seed 2601 --out data/heldout
python evaluate.py data/heldout --psm 11 --json docs/eval_heldout.json
python evaluate.py data/heldout --raw --psm 6                      # + the raw-photo baseline
python evaluate.py data/dev --clahe-sweep --presets flat_clahe
python tools/real_card_eval.py my_card_photos/ --lines tools/msa_card_lines.json --out docs/real_cards
python tools/figures.py --eval docs/eval_heldout.json --pipeline samples/photos/tag_shadow.jpg --out docs
```

## Project layout
```
rectify_tags.py          CLI: detect, rectify, natural + readable outputs, optional OCR
evaluate.py              detection + OCR of every light preset vs ground truth (+ CLAHE sweep, raw baseline)
tagfix/detect.py         card outline: contour + LSD-line quads, sign-consistent edge support, shape prior, refinement
tagfix/geometry.py       corner order, real shape from one photo (Zhang & He), rectification
tagfix/light.py          white balance (gray / white / paper), illumination flattening, CLAHE, presets
tagfix/ocr.py            Tesseract wrapper, upright check, field scoring (approximate substring match)
tagfix/pipeline.py       photo -> Result (card, natural, readable, text)
tools/make_tags.py       synthetic ID cards / luggage tags under harsh light, with ground truth
tools/real_card_eval.py  OCR accuracy on real photos of one card with known printed lines
tools/figures.py         the figures in this README
tests/                   pytest suite (the OCR test is skipped without Tesseract)
samples/                 6 photos (one per condition) + ground truth + outputs
docs/                    figures and evaluation logs
```
