# Sports Court Line Detector & Top-Down Tactical View

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 6**

Finds a futsal or basketball court's painted lines in a single photo taken from the stands, matches them to the official court template, computes the court-to-image **homography**, and produces a **top-down tactical diagram**. Players' feet (clicked, or given as pixel coordinates) are projected onto it in metres.

![pipeline](docs/pipeline.jpg)

## What's implemented

| Brief requirement | Where |
|---|---|
| Colour/edge-based line segmentation | `court/register.py`: floor region (colour, or texture when the run-off area is painted differently) → **white top-hat** + low-saturation test, with hysteresis so faint far lines stay whole |
| Hough line detection | `hough_lines`: `HoughLinesP` segments merged into long lines, duplicates suppressed (a thick painted line has two edges) |
| Match detected lines to a known court template | `court/templates.py` (FIFA futsal, FIBA basketball, any length/width). Every pair of "across" lines × pair of "along" lines × template line pair gives 4 corners → a homography. Thousands are solved at once and scored against the line pixels |
| Homography → warp to a top-down view | `topdown.py`: `_topdown.jpg` (the photo on the court plane) and `_tactical.png` (a clean diagram) |
| **Stretch:** mark a player's or ball's position and project it onto the top-down view | `--click` (left = team A, right = team B, middle = ball) or `--points "x,y;..."`; positions printed in metres and saved in JSON |
| Extra: least-squares refinement | the winning homography is refined so every template point sits on the nearest line pixel |
| Extra: a confidence score + manual fallback | two-way agreement score (0–1). Below 0.5 the tool warns; `--manual` / `--landmarks` takes 4+ clicked landmarks instead |
| Extra: measurable accuracy | `tools/make_court_views.py` renders views with exact geometry, `evaluate.py` scores them |

## Quick start

```bash
pip install -r requirements.txt

python topdown.py samples/photos/basketball_01.jpg --court basketball          # automatic
python topdown.py photo.jpg --court futsal --length 36 --width 18              # your campus court's real size
python topdown.py photo.jpg --court futsal --click                             # click players' feet
python topdown.py photo.jpg --court basketball --points "634,319;693,325" --teams "A,B"
python topdown.py photo.jpg --court futsal --manual                            # click 4+ landmarks instead
python -m pytest -q tests
```

**Measure your court first.** Campus futsal courts are rarely the 40 × 20 m international size, and a wrong size skews every position. **Click the feet**, where the player touches the floor. The homography is only valid on the floor plane, so a head would land metres behind the player; that is also why players look stretched in the warped photo.

**Shooting tips:** from the stands on one side, high enough to see both touchlines/sidelines, with most of the court in frame. Use the camera's full resolution: far lines are thin.

## How it works

1. **Floor.** The region with the colour of the bottom-centre of the photo, minus busy texture (a crowd), holes filled. If the fit is not convincing, it retries with a purely texture-based floor (courts whose run-off area is a different colour).
2. **Line pixels.** White top-hat (13 px) on brightness: thin bright structures survive, glare and white shirts mostly don't. Pixels must also be unsaturated, *or* clearly less saturated than the floor. A 1-px far line mixes with the floor colour and would otherwise be lost. Hysteresis (strong 14 / weak 7) keeps faint lines connected.
3. **Lines.** `HoughLinesP` → segments grouped into infinite lines (within 2.5° and 6 px), weighted principal-axis fit, near-duplicates merged.
4. **Two families.** The camera is on one side, so lines *along* the court (touchlines, sidelines, lane lines) look roughly horizontal (within 35°). The rest run *across* it.
5. **Hypotheses.** For every 2 across-lines × 2 along-lines, the 4 intersections are paired with every choice of 2 template lines per direction, in both orders. Each pairing gives a 4-point homography, solved in batches (8 × 8 systems in NumPy, up to ~100k per photo). Implausible ones are discarded: mirrored, collapsed, or with the near side not at the bottom.
6. **Scoring.** Every hypothesis is scored with a distance transform of the line mask: template points near a line pixel add up, and points far from any line cost a little (players hide some lines). The best 120 are re-ranked by a **two-way F-score**: how much of the projected template lands on lines × how much of the detected lines the template explains. The second half catches homographies that pile the whole court onto a few strong lines.
7. **Refinement.** SciPy least squares on the distance transform (soft-L1), so every visible template point is pulled onto its line.
8. **Outputs.** The template is drawn onto the photo, the photo is warped to the court plane (30 px/m), and a tactical diagram is drawn with the projected feet.

## Results

`tools/make_court_views.py` renders broadcast-style photos (1280 × 720) with **exact ground truth**. The court is painted to scale (8 cm futsal / 5 cm basketball lines, painted keys, a differently coloured run-off area, scuffs, glare). A pinhole camera sits 5–14 m behind the near side and 7–15 m up, with a random aim and a slight roll. Players are drawn standing up, with shadows, and the stands are filled with a crowd. Errors are measured in **metres on the court**: every visible 1 m grid point is mapped back through the estimated homography. A fit counts as correct when the mean error is under 25 cm.

**Held-out sets** (seeds never used while developing) — `docs/evaluation.txt`:

| Set | Correct | Median error (correct fits) | Player position error | Time |
|---|---|---|---|---|
| Basketball, wide shots | **30 / 30** | **4.3 cm** | 4.0 cm | 1.8 s |
| Futsal, wide shots | 20 / 30 | 8.3 cm | 7.1 cm | 0.4 s |
| Futsal, zoomed broadcast shots | 2 / 12 | 12 cm | 14 cm | 0.4 s |

**The confidence score is honest.** Over all 72 photos, every correct fit scored ≥ 0.5, and 12 of the 20 wrong or failed ones scored below it. Those are exactly the cases where the tool tells you to switch to `--manual`.

**Re-check on fresh sets** (seeds 8101–8103, generated after the code was final; identical results with OpenCV 5.0 and 5.1):

| Set | Correct | Median error (correct fits) | Player position error |
|---|---|---|---|
| Basketball, wide shots | 27 / 30 | 4.2 cm | 3.8 cm |
| Futsal, wide shots | 23 / 30 | 8.8 cm | 7.9 cm |
| Futsal, zoomed broadcast shots | 2 / 12 | 11.7 cm | 11.5 cm |

All 52 correct fits scored ≥ 0.5 again, and 15 of the 20 misses were flagged below it. The 3 basketball misses are far, low views where the whole court is a thin strip. They returned no fit at all ("try --manual"), not a wrong one.

The futsal result can depend on a few pixels. OpenCV 5.1 draws one test render (seed 7) slightly differently: 668 pixels change, by at most 6 grey levels. That alone flips its fit from correct to wrong (flagged at 0.44). The test suite therefore checks futsal on 4 views and asks for at least 3 correct, instead of passing or failing on one borderline view.

**Why futsal is harder than basketball.** Basketball has six lines along the court (sidelines, lane lines, three-point corners) and five across it. Futsal has only **two** along it, the touchlines, and the far one is a 1–2 px line in a 720p photo. When it is not detected there is no second along-line, so no 4-line hypothesis can be formed. Zoomed shots usually show only one line in each direction, and then the centre circle and penalty arcs would have to carry the fit. That is the natural next step (fit an ellipse and use it as a conic correspondence) and good material for the report.

## Known limitations
- Needs **≥ 2 lines in each direction**. Use `--manual` otherwise.
- `--click` and `--manual` open a window. Without a screen (Colab, SSH) they stop with a message: use `--points` and `--landmarks` there. Closing the window with its X counts as done.
- Assumes **white lines** and a camera on **one side** of the court (the near side ends up at the bottom of the diagram). Coloured lines need a different colour test in `line_mask`.
- **Floor plane only:** heads, the ball in the air and the basket are not on the plane.
- **Synthetic numbers.** On real photos there is no ground truth. Click 6–8 landmarks by hand, compare them with the automatic fit, and report that error next to the numbers above.

## Project layout
```
topdown.py                CLI: automatic or manual homography, players, overlay / top-down / tactical outputs
evaluate.py               grid error in metres, player error, confidence vs ground truth
court/templates.py        futsal (FIFA) and basketball (FIBA) line templates, any size
court/register.py         floor, line mask, Hough lines, hypotheses, scoring, F-score, refinement
tools/make_court_views.py synthetic stands views with exact homography (--zoom for tight shots)
tools/pipeline_figure.py  the figure above
tests/                    pytest suite
samples/                  2 basketball + 2 futsal photos (+ ground truth) and their outputs
```
