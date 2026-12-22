# Ring-Road Lane Detector with Lane-Departure Warning

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 2**

A classical, explainable lane-marking detector for Cairo Ring-Road-style dashcam footage. Every decision is a plain OpenCV operation with a named parameter, so a regulator could audit it line by line, unlike a black-box CNN. It tracks the ego lane, estimates the car's lateral offset in metres and raises a lane-departure warning.

![pipeline](docs/pipeline.jpg)

`docs/demo.mp4` shows 8 s of day driving followed by 8 s of night driving (night is shown in `--debug` view).

## What's implemented

| Brief requirement | Where |
|---|---|
| grayscale + blur → Canny | `LaneDetector.edges` |
| trapezoidal ROI mask | `roi_polygon`, `LaneConfig.roi_*` |
| HoughLinesP | `LaneDetector.segments` |
| slope-based left/right separation | `segments`: dy/dx sign and range, plus image side |
| temporal smoothing across frames | `_smooth`: alpha-beta (constant-velocity) tracker, outlier gating, hold-over through dash gaps |
| **Stretch:** lane-departure warning (distance from lane centre) | `_offset`, `_departure` (offset in metres, hysteresis), HUD in `overlay.py` |
| **Stretch:** robustness across day/night clips | `evaluate.py` table below, plus `tools/make_dashcam.py --night` |
| Extra: white top-hat before Canny | removes wide regions (repair patches, shadows, barrier, car bodies) and keeps thin bright markings |
| Extra: candidate-line grouping and ego-line choice | `pick_line_segments` |
| Extra: lines constrained through a learned vanishing point | `_update_vp`, `fit_side` |
| Extra: per-frame CSV log, debug view, every parameter as a CLI flag | `detect_lanes.py` |

## Quick start

```bash
pip install -r requirements.txt

python detect_lanes.py samples/day_demo.mp4               # -> out/day_demo_lanes.mp4 + out/day_demo_log.csv
python detect_lanes.py samples/night_demo.mp4 --debug     # ROI, Hough segments, Canny inset
python detect_lanes.py my_dashcam.mp4 --roi-top 0.6 --roi-bottom 0.85   # fit the ROI to your camera
python detect_lanes.py my_dashcam.mp4 --no-smoothing      # ablation: raw per-frame lines
python detect_lanes.py frame.jpg --debug                  # single image
python evaluate.py samples/*.mp4 --ablation               # score against ground truth
python -m pytest -q tests
```

Every field of `LaneConfig` is also a flag (`--canny-low 40`, `--hough-max-gap 60`, `--warn-on-m 0.5`, ...), or pass a JSON file with `--config my_camera.json`.

**Using your own footage:** the defaults assume a windscreen camera with the hood in the bottom ~8% of the frame. Run once with `--debug`, then move `--roi-top` / `--roi-bottom` until the cyan trapezoid covers your lane up to about 15 m ahead and stops above the hood. Any resolution works (see Results).

## How it works

1. **Grey + 5×5 Gaussian blur.**
2. **White top-hat** with a horizontal 1×(0.09·W) element. Anything brighter than its surroundings *and narrower* than ~9% of the frame survives: lane paint does, but asphalt patches, bridge shadows, the concrete median and car bodies don't. This one step lifts day-time accuracy from 85% to 94% (ablation below).
3. **Canny.** At night the thresholds scale down with the ROI's contrast (99.5th − 50th percentile), so dim far markings still produce edges.
4. **Trapezoidal ROI** from the hood up to ~15 m ahead. That is deep enough to always contain a full dash *and* gap, and wide enough at the bottom to keep the flattened line of a drifting car.
5. **HoughLinesP**, then keep segments with 0.35 ≤ |dy/dx| ≤ 6. Negative slope = left line, positive = right line (image y points down).
6. **Pick the ego-lane line per side.** Extend every segment to the bottom row and group segments that land within 0.07·W of each other (both edges of one painted line land together). Take the group closest to the tracker's prediction, or the innermost well-supported group when not yet tracking.
7. **Fit x = m·y + b** (x as a function of y, so near-vertical lines are fine), length-weighted, through the **vanishing point**. The VP is learned online as the median intersection of confident left/right pairs. A single short dash then only has to give a direction, not a position.
8. **Track** each line's x at the ROI's top and bottom rows with an **alpha-beta filter** (α = 0.5, β = 0.15). Plain averaging lags a drifting car by several frames, which is exactly when the warning matters. Measurements that jump more than 0.08·W from the prediction are ignored (up to 3 frames in a row). Lines coast through dash gaps for up to 12 frames.
9. **Offset and warning.** At the bottom row, offset = (image centre − lane centre) / lane width × 3.6 m (positive = car right of centre). The warning comes on above 0.60 m and clears below 0.50 m (hysteresis, so it doesn't flicker).

## Results

`tools/make_dashcam.py` renders dashcam clips with **exact ground truth**. The road is drawn top-down in metres (4 m dashes / 8 m gaps, a solid yellow median edge, a solid white right edge, asphalt texture, repair patches, bridge shadows) and projected through a pinhole camera 1.3 m above the road. A concrete median barrier, light poles, other vehicles and the hood act as distractors. The car wanders sideways and makes deliberate drifts toward the lines, and the warning ground truth is |offset| > 0.6 m. Night clips add darkness, a headlight cone, retro-reflective paint, tail-lights, glare and 3× sensor noise.

**Held-out clips** (seeds never used while tuning; 3 day + 3 night, 12 s each, 960×540 @ 30 fps):

| | Day | Night |
|---|---|---|
| Frames with both lines reported | 98.4% | 99.5% |
| **Accurate** (both lines within 15 px at near and mid rows) | **93.8%** | **94.5%** |
| Mean error at near / mid / far row | 5.7 / 3.7 / 2.4 px | 5.6 / 3.5 / 2.0 px |
| Lateral offset error | 1.8 cm | 1.8 cm |
| Departure events warned | 5 / 5 | 6 / 6 |
| Warning recall / precision (frame level) | 99.7% / 93% | 99.3% / 84% |

Frame-level precision is below 100% mostly by design: the hysteresis keeps the warning on until the offset drops under 0.5 m, while the ground truth switches off at 0.6 m.

**Ablation** (same held-out clips, `docs/ablation_holdout.txt`):

| Variant | Day accurate | Night accurate | Lines reported | Jitter |
|---|---|---|---|---|
| Full pipeline | **93.8%** | **94.5%** | 99.0% | **1.54 px** |
| without top-hat | 85.1% | 93.1% | 98.9% | 2.21 px |
| without vanishing point | 92.8% | 93.3% | 99.0% | 1.71 px |
| without temporal smoothing | 66.7% | 66.6% | 67.1% | 3.53 px |

Without smoothing, a line is only reported on ~67% of frames: in the rest, the ROI sits in the gap between dashes. When it is reported it is precise (4.5 px), but the overlay shakes 2.3× more.

Speed: 100–140 fps at 960×540 on 2 CPU cores, including drawing and video encoding (about 45 fps for 1080p input).

**Any resolution.** Frames are processed at 960 px wide internally (`--work-width`), and lines are mapped back to the original pixels. The overlay is drawn at full resolution. Same clips, resized:

| Input size | Day accurate | Night accurate |
|---|---|---|
| 640 × 360 | 93.8% | 95.4% |
| 960 × 540 | 93.8% | 95.4% |
| 1920 × 1080 | 92.1% | 93.8% |

Before this was added, 1080p day footage dropped to 87.5%, because the Hough settings are pixel counts.

Reproduce:
```bash
for s in 101 102 103; do python tools/make_dashcam.py --seed $s --out data/day_$s.mp4; done
for s in 111 112 113; do python tools/make_dashcam.py --seed $s --night --out data/night_$s.mp4; done
python evaluate.py data/*.mp4 --ablation
```

## Known limitations (good material for the report)
- **Curves.** A straight-line model fits the near field. On a tight bend, the far end of the overlay cuts the corner. The natural next step is a 2nd-order fit x = a·y² + b·y + c, or a bird's-eye warp with sliding windows.
- **Lane changes.** When the car crosses a line, left and right swap roles. The tracker re-locks, but expect a few frames of "NO LANE".
- **Faded paint, rain and glare** have not been measured. They need real footage: record some on the Ring Road or take clips from Kaggle's lane-detection datasets.
- **Synthetic data.** The numbers above come from rendered clips with exact ground truth. Report them alongside a qualitative check (and ideally ~100 hand-labelled frames) on real Cairo footage.
- **Vehicle edges** are filtered out (top-hat and slope gates), not measured. Estimating the distance to the car ahead from the horizontal edge of its under-body shadow would be a good extension for a 2-person team.

## Project layout
```
detect_lanes.py          CLI: video or image -> annotated output + CSV log
evaluate.py              accuracy, jitter, offset and warning metrics vs ground truth (+ --ablation)
lanes/detector.py        LaneConfig + LaneDetector (all pipeline stages)
lanes/overlay.py         lane fill, HUD offset gauge, warning banner, debug inset
tools/make_dashcam.py    synthetic day/night dashcam clips with exact ground truth
tools/pipeline_figure.py the 6-panel figure above, for any clip
tests/                   pytest suite
samples/                 8 s day + 8 s night clips with ground truth JSON
docs/                    demo video, pipeline figure, held-out results
```
