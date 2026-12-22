# Automated Bubble-Sheet Exam Grader

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 5**

Grades multiple-choice answer sheets from **phone photos**. It prints its own sheet template, reads the student ID and every answer, scores against a key, runs a class-level **item analysis**, and sends unclear marks to a human instead of silently mis-grading them.

![pipeline](docs/pipeline.jpg)
*Green = correct, red = wrong, blue ring = the right answer, orange = sent to review.*

## What's implemented

| Brief requirement | Where |
|---|---|
| Self-designed bubble-sheet template | `make_sheet.py` → printable A4 PDF + layout JSON (questions, options, ID digits configurable) |
| Homography-rectify the sheet with 4 corner markers | `find_markers` + `rectify`. The **top-left marker is hollow**, so sheets photographed sideways or upside down are read correctly |
| Adaptive threshold | `read_sheet`: after illumination flattening, plus an absolute ink floor |
| Contour detection of bubbles | `snap_bubbles`: round contours (printed rings, filled marks) pull each template bubble onto the paper, which corrects curl between the markers |
| Filled-bubble ratio per question | `fill_ratios`: ink fraction **and** mean darkness inside each bubble |
| Compare against an answer key | `grade.py --key` (one line of letters, or a `question,answer` CSV) |
| Per-student score + item analysis (facility per question) | `scores.csv`, `item_analysis.csv/.png`: facility, discrimination, point-biserial, option counts, KR-20 reliability |
| **Stretch:** flag multiple / ambiguous marks for manual review | `decide()` + `review.csv`: multiple marks, faint marks, ticks, half-filled bubbles, unreadable ID digits |
| Extra: student ID bubbles | 0–8 digit columns |
| Extra: finds wrong answer keys | a question with **negative discrimination** is reported: "check the answer key" |
| Extra: measurable accuracy | `tools/make_filled.py` simulates a class, `evaluate.py` scores the grader |

## Quick start

```bash
pip install -r requirements.txt

# 1. make and print the sheet (A4, print at 100% / "actual size")
python make_sheet.py --title "CSE381 Quiz 1" --questions 40 --options ABCDE --id-digits 6 -o sheets/quiz1

# 2. students fill them in; photograph each sheet (whole sheet visible, any angle or orientation)

# 3. grade
python grade.py --template sheets/quiz1.json --key key.txt --folder photos/ -o results/

# try it on the included simulated class
python grade.py --template samples/quiz1.json --key samples/class/key.txt --folder samples/class/photos -o results/
python -m pytest -q tests
```

Outputs: `scores.csv` (ID, score, %, the full response string, review reasons), `review.csv` (every item a human should look at), `item_analysis.csv` + `item_analysis.png`, and one annotated, rectified image per sheet in `annotated/`.

## How it works

1. **Corner markers.** On a downscaled copy, adaptive threshold → contour tree → convex 4-sided, near-square, solid contours. Of these, take the 4 similar-sized ones spanning the largest quadrilateral. The one with a hole in it is top-left, and the other three follow clockwise. This makes rotation (even 180°) irrelevant.
2. **Homography** from the 4 marker centres to their positions on the template, warped to 6 px/mm.
3. **Layout check: is this really a sheet of this template?** Four dark squares alone can't tell. For every template bubble, the printed ring must be darker than the paper 1.3 mm outside it (searched within ±1 mm for paper curl). This is checked per group: every option column, every block of 10 questions and every ID digit must have its rings. Then the positions *just beyond* the grid must be empty: one more option column, one more row below and above, one more ID digit. Because the grid repeats, a page found one row too high still puts a ring under almost every bubble, and the empty row above question 1 is what tells it apart.
   - A sheet from a **different template** (other options, question count or ID length) is refused with the reason, e.g. "the sheet has an extra option column that the template does not: wrong --template?".
   - If the check fails because **a corner marker is hidden** (a thumb, a shadow), the page is located from every L-shape of 3 markers. The 4th corner is estimated, the fit is refined on the printed rings (RANSAC with a fixed seed, so a photo is always read the same way), and fits one row or one option off are tried too. The fit is accepted only if it is the *only* one that passes, and the sheet is flagged for a look.
4. **Flatten the light:** divide by a dilated, median-blurred copy, so shadows and gradients go and the paper becomes uniformly white.
5. **Ink mask:** Gaussian adaptive threshold (block ≈ 2 bubble diameters, C = 12), **AND** grey < 170. The absolute floor removes light-grey eraser residue, which the adaptive threshold alone would still call ink.
6. **Snap bubbles:** contours with bubble-sized area and circularity > 0.65 are matched to the nearest template bubble (< 0.6 r). Unmatched bubbles move by the median shift of their neighbours.
7. **Two measurements per bubble** inside 0.7 r: the *fill ratio* (share of ink pixels) and the *darkness* (1 − mean grey). A third, the share of the printed ring that is visible, finds **hidden bubbles**. It is ≥ 92% on every uncovered bubble in the test sets and 17–54% under a finger. A hidden bubble without a clear mark sends its question to review ("cannot see E: covered or outside the photo?") instead of reading it as blank.
8. **Decide per question:**
   - exactly one bubble ≥ 0.55 fill and nothing else → that answer
   - two or more → `*` multiple, review
   - something between 0.12 and 0.55 fill that is also ≥ 0.19 dark → `?` faint/partial, review. This covers a lone faint mark and a clear mark with a second half-filled bubble.
   - else blank.

   Darkness is what separates a faint pencil mark from eraser residue: they can cover the same area. The thresholds come from the measured distributions below.
9. **Score**, then **item analysis** over the class (blank sheets left out):
   - facility p = share correct
   - discrimination D = p(top 27%) − p(bottom 27%)
   - corrected point-biserial r
   - option counts and the KR-20 reliability of the whole test

## Results

`tools/make_filled.py` simulates a class. Answers come from a simple item-response model (student ability vs item difficulty, each item with one tempting wrong option). Marks are pen or pencil with varying neatness, and the generator injects double marks, erased-and-changed answers, faint marks, ticks instead of fills, half-filled bubbles, blanks and forgotten ID digits. The photos add paper curl, perspective, ±12° rotation with 15% upside down, desk backgrounds, gradients, hand shadows, blur, noise and JPEG. The thresholds were set on a separate development class, never on these. Full output: `docs/evaluation.txt`.

| Test | Sheets / questions | Student IDs | **Silent errors** | Sent to review |
|---|---|---|---|---|
| Normal class, 40 × A–E | 30 / 1,200 | 30/30 | **0** | 6.5% |
| Stress: 3× the problems, 40 × A–E | 60 / 2,400 | 60/60 | **5 (0.21%)** | 19.9% |
| Stress: 3× the problems, 60 × A–D, 8-digit IDs | 40 / 2,400 | 40/40 | **1 (0.04%)** | 19.9% |
| Normal class, **one corner marker covered** on every photo | 30 / 1,200 | 30/30 | **0** | 7.2% |
| Stress class, **one corner marker covered** on every photo | 60 / 2,400 | 59/60 (1 flagged) | **4 (0.17%)** | 21.0% |

A *silent error* is a definite reading (a letter or blank) that differs from what the student meant, with no review flag. It is the error that matters. Upside-down photos were read correctly 19/19. The classes were generated fresh for this re-check (seeds 5101–5103) and no sheet failed to read.

By kind of mark (stress set, 40 × A–E):

| Mark | Read correctly | Sent to review | Silent errors |
|---|---|---|---|
| Clean answer | 100% | 0% | 0 |
| Blank | 100% | 0% | 0 |
| Erased and changed | 100% | 31% | 0 |
| Two marks | 100% | 100% | 0 |
| Half-filled | 100% | 58% | 0 |
| Faint | 97.2% | 97.2% | 3 |
| Tick instead of fill | 97.3% | 97.3% | 2 |

**Sheets that must not be graded** (none of these is graded silently):

| Photo | Result |
|---|---|
| Sheet printed from another template (8 layouts tried: 4 or 6 options, 30/50/60 questions, 0/5/8 ID digits) | refused with the reason, 8/8 |
| Blank sheet | read as blank, flagged "no answers marked at all" |
| No sheet in the photo, unreadable file, 10×10 image | refused with a message; the batch goes on |
| Same student ID on two sheets | warning + both sheets in `review.csv` |
| Rotated 90°/180°/270°, 600 px wide to 12 MP, greyscale | same reading as the original |

**What the re-check changed** (same photos, first version → now):

| Problem found | Before | After |
|---|---|---|
| One corner marker covered by a thumb (normal class) | **82.8% of answers silently wrong**, 0/30 IDs | 0 silent errors, 30/30 IDs |
| Same, stress class | 80.9% silently wrong, 0/60 IDs | 0.17% silent, 59/60 IDs (1 flagged) |
| Sheet from another template | graded (all blank or garbage) | refused, says which part differs |
| Bubbles under a finger | read as blank | sent to review |
| Blank sheet | 0/40, no warning, counted in item statistics | flagged, left out of statistics |
| Duplicate student IDs | not noticed | warned and listed for review |

Every silent error is a very light mark (a faint scribble or a thin tick) read as blank. Clean answers are never flagged. An erasure is flagged only when its residue is about as dark as a faint mark: the darkness distributions of the two overlap at 0.20–0.23, so no threshold can separate them perfectly. Here the grader errs toward asking.

Reproduce:
```bash
python make_sheet.py --title "CSE381 Final" --questions 60 --options ABCD --id-digits 8 -o data/final60
python tools/make_filled.py --template samples/quiz1.json --n 30 --seed 5101 --out data/normal
python tools/make_filled.py --template samples/quiz1.json --n 60 --seed 5102 --problems 3 --out data/stress
python tools/make_filled.py --template data/final60.json --n 40 --seed 5103 --problems 3 --out data/stress60
python tools/cover_marker.py data/normal data/normal_thumb --seed 77
python tools/cover_marker.py data/stress data/stress_thumb --seed 78
python evaluate.py --template samples/quiz1.json data/normal      # ... one folder at a time
python evaluate.py --template data/final60.json data/stress60
```

**Catching a wrong key.** One question of a 30-student class was graded with a deliberately wrong key (Q12: A instead of E).

![item analysis](docs/item_analysis_key_typo.png)

Q12 drops to D = −0.38: the strongest students "got it wrong" more than the weakest. One genuine but hard item (Q6) also dips slightly negative (−0.13), which is why the report says *check*, not *wrong*. With fewer than ~20 sheets the 27% groups are only a few students and these statistics get noisy; the tool says so.

Speed: about 0.1 s per sheet on 2 CPU cores, and about 2.4 s for a sheet with a hidden corner marker (the 3-marker search).

## Known limitations
- **Very faint marks and thin ticks** can read as blank (the 0.25–0.38% above). Asking for a dark pen or 2B pencil fixes most of it, and the sheet says so.
- **The whole sheet should be in the photo.** One hidden corner marker is recovered (and flagged); two are not, and that sheet is refused. Bubbles hidden under a finger are sent to review, so a thumb over the answers costs review time.
- **Item analysis is classical test theory.** It needs a reasonable class size (≥ 30 is comfortable).
- **Synthetic numbers.** The brief suggests 10–20 real sheets filled by volunteers: print `samples/quiz1.pdf`, fill some with deliberate mistakes, and report them next to these numbers.

## Project layout
```
make_sheet.py            printable sheet (PDF/PNG) + layout JSON
grade.py                 grade a folder -> scores, review list, item analysis, annotated sheets
evaluate.py              silent-error / review-rate / ID accuracy vs simulated truth
omr/template.py          sheet layout + rendering (all positions in mm)
omr/grader.py            markers, homography, flattening, threshold, snapping, fill, decisions
omr/analysis.py          facility, discrimination, point-biserial, KR-20
omr/layout.py            layout check (printed rings), 3-marker recovery, hidden-bubble test
tools/make_filled.py     simulated class: filling, mistakes, curl, photography
tools/cover_marker.py    copy a class with one corner marker covered on every photo
tools/pipeline_figure.py the figure above
tests/                   pytest suite
samples/                 quiz1 sheet (PDF/PNG/JSON), 8 simulated photos + key + truth, graded results
docs/                    figures, evaluation output
```
