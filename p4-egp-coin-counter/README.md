# Egyptian Coin Counter & Sorter

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 4**

Counts and classifies scattered Egyptian coins in one overhead phone photo and adds up the total in EGP. The scale comes from an ordinary ID-sized card (bank, national ID or student card, 85.6 × 54 mm) placed anywhere in the frame.

![pipeline](docs/pipeline.jpg)

## Coins it knows

| Coin | Diameter | Colour | In circulation |
|---|---|---|---|
| 25 piastres | 21 mm | silver (nickel-plated steel) | yes |
| 50 piastres | 23 mm | gold (brass-plated steel) | yes, 2007–date |
| 1 pound | 25 mm | bimetallic: brass centre, nickel ring | yes |
| 50 piastres, old large type | **25 mm** | gold (all brass) | 2005, still turns up |

The specs are from the Numista catalogue (see `coins/denominations.py`). Note the last row: the old 50-piastre coin is **exactly the size of the 1-pound coin**, so size alone cannot separate them. That is the brief's stretch goal (a colour check for similarly sized coins), and the results below show it is not optional. Add other coins with a small JSON file (`--spec`).

## What's implemented

| Brief requirement | Where |
|---|---|
| Gaussian blur → HoughCircles | `count_coins()`: the radius range comes from the real coin sizes in mm |
| Radius-based denomination binning, calibrated against a known in-frame reference | ID-1 card found automatically (`find_card`, sub-pixel `refine_card`) → px/mm |
| Total value | per-photo total and a total across a folder |
| **Stretch:** colour check for similar-sized coins | white balance on the card, Lab b* of the coin centre and ring → silver / gold / bimetal |
| Extra: perspective correction | the card's 4 corners give a homography to a metric top-down view, so a tilted phone no longer distorts sizes |
| Extra: sub-pixel diameters | edge position on 96 rays per coin, then a robust least-squares circle fit |
| Extra: "check me" flags | unknown sizes and size/colour disagreements are drawn in red instead of being silently guessed |
| Extra: optional one-photo calibration | `--calibrate` with a photo of known coins |
| Extra: measurable accuracy | `tools/make_coins.py` + `evaluate.py` |

## Quick start

```bash
pip install -r requirements.txt

python count_coins.py samples/photos/table_01.jpg          # -> out/table_01_coins.jpg + .json
python count_coins.py --folder samples/photos --topdown    # batch + rectified top-down views
python count_coins.py photo.jpg --no-colour                # size only (ablation)
python count_coins.py photo.jpg --no-legacy                # only the 3 current coins
python count_coins.py photo.jpg --px-per-mm 6.2            # no card: you know the scale
python -m pytest -q tests
```

**Taking the photo:** plain, non-shiny surface, coins not overlapping (touching is fine), the card fully visible and lying flat, phone roughly overhead (up to ~20° of tilt is corrected). Avoid hard shadows and reflections on the coins. Any phone resolution works: photos larger than 2000 px are processed at 2000 px, which is quicker and uses less memory.

In a batch, unreadable files and photos with no card are listed as "not counted", and the rest of the batch goes on. If no card is found, the program says so instead of guessing a scale.

## How it works

1. **Find the card.** Canny on a downscaled copy, closed to merge the card's print into one region. Then find convex 4-gons whose side ratio is within 30% of 85.6/54 = 1.59. The tolerance is wide because a tilted phone squeezes the card's *apparent* ratio anywhere between 1.3 and 1.9 (measured on the tilted test set).
   - **Side check.** A candidate must have an edge along at least 65% of *every* side (within ±3 px). A real card has straight edges all the way round. The outline of a cluster of coins touches its hull at only a few points, so it fails.
   - **Colour fallback.** If no grey-level edge map gives a card, a *chroma* edge map is tried (distance from neutral grey in Lab). This catches a white or grey card on coloured cloth of the same brightness.
   - The best candidate is scored by area × fill × side support × ratio match.
2. **Sub-pixel card corners.** Along each side, find the strongest edge across 40 normals (parabolic peak), fit a line (Huber), and intersect the lines. The rounded card corners are skipped.
3. **Metric top-down view.** The four corners give a homography that maps the card to an 85.6 × 54 mm rectangle at the photo's own resolution. The whole table is warped with it, so **1 mm = P px everywhere**, even if the phone was tilted.
4. **White balance on the card.** Scale the channels so the card comes out neutral grey. Gold vs silver then no longer depends on the lamp colour.
5. **HoughCircles** on the blurred grey image. The radius range is (smallest coin − 2 mm) to (largest coin + 2 mm), and the minimum centre distance is 0.85 × the smallest diameter. Circles on or near the card are ignored.
6. **Sub-pixel diameter.** Cast 96 rays from each centre and take the strongest edge on each (sub-pixel). Drop rays that hit a touching neighbour (> 6% from the median), then fit a circle by least squares. Hough's own radius is quantised to whole pixels, which here is ~0.2 mm, a tenth of the 2 mm gap between coin sizes.
7. **Colour.** Median Lab b* (yellowness) of the centre disc (< 0.42 r) and of the ring (0.72–0.88 r). Both yellow = gold, neither = silver, centre yellow and ring not = bimetal.
8. **Classify.** cost = (size error / 0.45 mm)² + 9 if the colour disagrees, take the lowest. Anything more than 1.3 mm from every known size is reported as unknown. Disagreements are flagged.

![features](docs/feature_space.png)
*Held-out coins in feature space. Left: by size and yellowness, the 1 EGP (green) and old 50 PT (blue) overlap completely. Right: the bimetal test (centre minus ring) separates them cleanly. Note that every measured diameter is ~0.55 mm small (see Known limitations).*

## Results

`tools/make_coins.py` renders overhead photos with coins drawn to scale (metallic shading, raised rim, relief, reeded edge, contact shadows), about 20% of them old 50 PT coins. The coins lie on wood, cloth, dark or paper backgrounds, with a white ID-1 card, colour casts, uneven light, blur, noise and JPEG compression. True positions and denominations are known.

These are fresh sets, generated after all tuning (seeds 9191 / 9292 / 9393). None of their photos was looked at while the code was being changed.

| Test set | Photos / coins | Found (recall / precision) | Denomination correct | **Photos with the exact total** |
|---|---|---|---|---|
| Near-overhead | 40 / 487 | 100% / 100% | **99.8%** | **100%** |
| Strongly tilted (up to ~20°) | 25 / 343 | 100% / 100% | 98.8% | **100%** |
| Crowded (28–34 coins, several touching) | 15 / 460 | 100% / 100% | 97.6% | **93.3%** |
| Card removed from the photo (inpainted) | 45 | refused with "reference card not found" in **45 / 45** | | |

Denomination can be "wrong" while the total is still exact: the current 50 PT and the old 2005 50 PT are worth the same.

**Ablation** (fresh near-overhead / tilted sets):

| Variant | Denomination correct | Exact total |
|---|---|---|
| Full pipeline | **99.8% / 98.8%** | **100% / 100%** |
| Without the colour check (size only) | 81% / 79% | 15% / 8% |
| Without rectification (one px/mm scale, no homography) | 78% / 40% | 42.5% / 12% |
| With a one-photo calibration offset | 98.4% / 98.5% | 95% / 96% |

**Photo size** (the same 30 photos, resized; 356 coins):

| Size | Recall | Exact total | Time per photo |
|---|---|---|---|
| 800 × 600 | 100% | 96.7% | 0.08 s |
| 1600 × 1200 | 100% | 100% | 0.12 s |
| 4000 × 3000 (12 MP) | 100% | 100% | 0.18 s |

**What the re-check changed** (the first version on the same sets):

| Problem found | Before | After |
|---|---|---|
| One unreadable file in `--folder` | whole batch crashed | skipped and listed, batch continues |
| Grey card on light-purple cloth, 2000 px copy | card not found | found (colour fallback) |
| Crowded pile, grey card on grey paper | coin cluster taken as the card, 0 of 32 coins | 32 / 32, exact total |
| Original tilted set (seed 202) | 97.1% recall, 96% exact | 100% recall, 100% exact |
| Real phone photos, one tilted 1 EGP coin, **no card** (2 of 24) | the oval coin was taken as the card: "0 coins, 0.00 EGP", no warning | refused: "reference card not found" (a card must fill its 4 corners and keep opposite sides about equal); regression test on the real photo |
| 12 MP photos, steep tilt | top-down canvas could exhaust memory | capped to a window around the card |

What the ablation shows:
- **Colour is essential** as soon as an old 50 PT is in the pile: it is counted as 1 EGP, and almost every total is wrong.
- **Rectification** matters even for small tilts. Without it, coins on the far side of a tilted photo look smaller by more than the 2 mm gap between sizes (errors up to 7 mm).
- The **one-photo calibration** did *not* help on this data. The measured diameters are biased by −0.55 mm on average, but that bias depends on the background (larger on dark cloth), so an offset taken from one photo over-corrects the others. It is still offered for real setups with one fixed surface. Report it as a negative result.

If a wrong rectangle is ever taken as the card, the mistake shows in the output instead of being hidden. Most coins come out flagged ("unknown size", "size says 1 EGP but colour looks silver"), and the CLI prints a warning that the scale is probably wrong. The magenta outline shows what was used.

Reproduce:
```bash
python tools/make_coins.py --n 40 --legacy 0.25 --seed 9191 --out data/heldout
python tools/make_coins.py --n 25 --legacy 0.25 --tilt 0.12 --seed 9292 --out data/tilted
python tools/make_coins.py --n 15 --coins 28,34 --legacy 0.25 --seed 9393 --out data/crowded
python tools/make_coins.py --n 1 --only 1egp --coins 8,10 --seed 99 --out data/calib
python count_coins.py --calibrate data/calib/photos/coins_000.jpg --known 1egp
python evaluate.py data/heldout data/tilted data/crowded --calib out/calibration.json
# other photo sizes: add --scale 0.5 or --scale 2.5 to make_coins.py
```

## Known limitations
- **Systematic size bias (−0.55 mm).** The strongest edge sits on the coin's darker rim, just inside the true outline. It is harmless here because the gap between sizes is 2 mm, but tighter coin sets would need a better edge model. Real coins have different rims, so measure your own bias on real photos.
- **Overlapping coins** (one on top of another) are not handled: a partly hidden coin gives a short arc and a wrong radius. Touching coins are fine. In crowded piles, about 2% of coins get the wrong size class (usually the two 50 PT types, which are worth the same).
- **Worn or dirty coins and strong reflections** change the colour test. The thresholds (`gold_b`) may need tuning on your phone's photos.
- **Synthetic numbers.** Collect 15–20 real photos (the brief suggests self-captured, varied counts and arrangements), count them by hand, and report those totals next to the synthetic ones.

## Project layout
```
count_coins.py            CLI: annotate photos, JSON per photo, totals, --calibrate
evaluate.py               recall / precision / denomination / exact-total / diameter error + ablations
coins/denominations.py    coin specifications (edit or pass --spec)
coins/counter.py          card -> homography -> white balance -> Hough -> radius fit -> colour -> class
tools/make_coins.py       synthetic overhead photos with ground truth (--tilt, --legacy, --only)
tools/pipeline_figure.py  the figures above
tests/                    pytest suite
samples/                  example photos (+ ground truth), a calibration photo, annotated outputs
```
