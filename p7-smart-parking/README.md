# Smart Parking Occupancy Counter

From one fixed camera over a car park, report which marked bays are occupied, every minute, all day. Then log the occupancy and chart it.

CSE381 Computer Vision, Tier 2 project 7.

![pipeline](docs/pipeline.jpg)

**Result.** On days it never saw, the system gets **98.4–99.3% of bay-frames right**. It also gets **98.5% at a second car park** with a different camera and lens, using only that car park's own calibration. The two baselines the brief mentions do much worse: edge density per bay gets 48–73%, and MOG2 foreground gets 66–80%.

| Brief asks for | Where |
|---|---|
| One-time camera calibration | `calibrate_camera.py` (chessboard → K + lens distortion), then `define_lot.py` (camera pose from 4–8 measured ground points, `solvePnP`) |
| Bay ROI definition | Bays measured in metres (`layout.json`) and projected through the calibrated camera. Hand-drawn image quads are also accepted. |
| MOG2 or edge density per bay | Both are implemented as baselines (`--method mog2`, `--method edges`) and compared. |
| Per-bay occupancy classification | A logistic-regression classifier on lighting-normalised features. Each bay is sampled on the ground and at roof height. |
| Temporal smoothing | Hysteresis: running average, two thresholds, 2-frame confirmation |
| Data: fixed camera over time | `tools/make_carpark.py` renders full days with exact ground truth. `tools/pklot_to_lot.py` converts the public PKLot dataset. |
| Stretch: log occupancy over a day + chart | `occupancy.csv` (one row per frame), `occupancy.png`, `summary.json` (peak and time, stay length per bay) |
| Extra | Shake stabilisation, a check that the empty-lot photo really is empty, evaluation with ablations, and a second-site transfer test |

## Quick start

```bash
pip install -r requirements.txt

# one-time setup (sample files from the simulated car park)
python calibrate_camera.py samples/setup/calib -o samples/setup/camera.json
python define_lot.py --camera samples/setup/camera.json --points samples/setup/reference_points.json \
                     --layout samples/setup/layout.json --frame samples/setup/frame.jpg -o samples/setup/lot.json

# monitor a clip (07:30-10:30, one frame every 2 minutes)
python parking_monitor.py samples/clip/day.mp4 --lot samples/setup/lot.json --model models/occupancy.json \
                          --empty samples/clip/empty.jpg --truth samples/clip/day.json -o out/sample
python -m pytest -q tests
```

Outputs go to `out/sample/`:
- `annotated.mp4`: every bay green or red, with time and free count
- `occupancy.csv`: time, occupied, free, rate, then 0/1 per bay
- `occupancy.png`: the rate over time plus a timeline per bay
- `summary.json`: peak and its time, mean rate, and hours, visits and mean stay per bay

`samples/output/` has the result of exactly these commands: 98.5% of bay-frames right. The run takes about 25 frames per second on 2 CPU cores, including writing the video.

### Your own car park
1. **Calibrate the lens** before mounting the camera. Print a 9×6 chessboard and take 10–20 photos, *including the corners of the frame*. The tool warns if the board never reached large parts of the frame.
2. **Measure 6–8 ground points** with a tape, e.g. painted-line corners at the ends of each row. Write their positions in metres and the pixel where each appears in a frame (`reference_points.json`). With a screen, `define_lot.py` lets you click them instead.
3. **Describe the bay rows** in `layout.json`: origin, count, bay width and depth, plus one or two aisle areas used as a lighting reference. Run `define_lot.py` and look at `lot_check.jpg`: the outlines must sit on the painted lines.
4. **Label one or two days**, about one frame every 10 minutes (a `"0110…"` string per frame). Then `python train.py clip.mp4 --truth labels.json --empty empty.jpg --lot lot.json --stride 10`.
5. Run `parking_monitor.py` on live or recorded footage.

## How it works

1. **Calibration.**
   - Intrinsics come from the chessboard: `findChessboardCorners`, `cornerSubPix`, then `calibrateCamera` with k3 fixed. Fitting k3 with an ordinary lens fits noise, and the bad extrapolation lands exactly at the frame edges where the car park is.
   - The camera's pose over the car park comes from the measured ground points (Z = 0) via `solvePnP` + LM refinement.
   - From then on, any point in metres projects to the right pixel, lens distortion included.
2. **Bay sampling.**
   - Every bay is resampled into the same 32×64 patch (its width × depth, trimmed by 12% so painted lines stay out), whether it is near or far.
   - With a calibrated camera, each bay is sampled **twice: on the ground and on the plane 1 m above it** (roof height).
   - Seen from the front, a car in the near row hides the front of the bay behind it at ground level. At roof height the ray to that bay passes 3–4 m above the near car, so the neighbour can't leak in.
   - Uncalibrated image quads (e.g. PKLot) are sampled on the ground only.
3. **Stabilisation.** The camera on its pole sways a few pixels. Each frame is aligned to *the frame the bays were defined on* (saved with the lot file) by phase correlation of edge images. Jumps over 25 px are treated as glitches.
4. **Features per bay and height** (8, all normalised by the frame's typical asphalt brightness, measured in the aisles):
   - edge density, with Canny thresholds that follow the light
   - mean and spread of gradient magnitude
   - texture
   - mean and 90th-percentile chroma
   - the share of pixels much darker and much brighter than asphalt

   With an empty-lot photo, two more compare each bay with it: the brightness difference and the change in gradient structure. Bays that are *not* empty in that photo (overnight cars) are detected and get the median of their row instead.
5. **Classifier.** Logistic regression on the standardised features (20 with the empty photo), with balanced class weights. It is stored as plain JSON (`models/occupancy.json`, a few dozen numbers, no pickles).
6. **Smoothing.** A running average of each bay's probability. A bay turns occupied when it stays above 0.6 for 2 frames, and free when it stays below 0.4 for 2 frames. One frame with a passer-by or a passing car doesn't flip a bay.

## Results

### Test data
`tools/make_carpark.py` renders a car park of 30 bays in three rows, the far two back to back, seen by a pole camera 18 m up with barrel distortion. It produces 12-hour days at one frame a minute (721 frames).
- Cars are 3D boxes (body + glass cabin), painted and shaded by a sun that moves east to west. Shadows are long in the morning, evening and winter, and fade out near sunset.
- Also in the scene: drifting clouds, camera auto-exposure, sensor noise and camera sway (single-frame gusts up to 57 px on the windy day).
- People walk through, cars drive along the aisles, and some are caught half-way into a bay. Arrivals peak in the morning, with stays from 10 minutes to all day and overnight cars.
- Colours include greys that match the asphalt, and 4% of drivers park over the line.
- Every frame has the true state of every bay.

The model was trained on three days (spring, summer and winter: `day1`, `day4`, `day5`). Every number below is from days and a car park it **never saw**.

| Test set | Learned + smoothing | Edge density | MOG2 | Count exactly right* | False flips per bay per day |
|---|---|---|---|---|---|
| Summer day (sunset at 18:54, long evening shadows) | **98.37%** | 73.41% | 74.80% | 83.2% | 1.03 |
| Winter day (low sun all day, 2× sway) | **98.79%** | 48.46% | 65.58% | 81.8% | 0.67 |
| Windy day (5× sway, gusts up to 57 px) | **99.29%** | 53.98% | 80.25% | 97.5% | 0.50 |
| **Another car park** (other camera height, angle, lens, ground) | **98.50%** | 70.12% | 73.75% | 87.9% | 0.37 |

\* Every bay right in that frame, so a "free spaces" sign shows exactly the right number. A bay may lag the truth by up to 2 frames, which is the smoothing's confirmation time. The share with no lag allowed is in `docs/eval_site0.txt`. Detected changes lag true ones by 1.4–1.5 frames on average.

The edge and MOG2 baselines are both given their best threshold, chosen on the training days.

### Ablation (summer / winter / windy day)

| Variant | Accuracy | Count exactly right* | False flips per bay per day |
|---|---|---|---|
| Full | 98.37 / 98.79 / 99.29% | 83.2 / 81.8 / 97.5% | 1.03 / 0.67 / 0.50 |
| Ground patch only (no roof-height sample)† | 96.2 / 96.9 / – | 60 / 49 / – (exact, no lag) | |
| Without the lens-distortion model | 96.62 / 98.15 / 98.04% | 57.7 / 66.4 / 74.8% | 2.07 / 2.63 / 3.00 |
| Without the empty-lot photo | 98.01 / **99.13** / 99.18% | 75.6 / **91.5** / 93.9% | 1.27 / 0.47 / 0.53 |
| Without smoothing | 98.96 / 99.02 / 98.91% | 80.9 / 72.8 / 93.2% | 3.97 / 5.53 / 14.17 |
| Without stabilisation | 98.46 / 98.82 / 99.29% | 85.6 / 82.5 / 96.7% | 0.97 / 0.53 / 0.57 |
| Without smoothing *or* stabilisation (windy) | – / – / 98.09% | – / – / 86.8% | – / – / 23.67 |

† Measured during development with a one-day model (`ground only → ground + 1 m`: 96.2 → 97.7% summer, 96.9 → 98.4% winter).

What the ablation shows:
- **Calibration pays for itself.**
  - With the lens model, the bays land within 1.1 px of their true position on average (worst 2.5 px).
  - With the same clicks but distortion ignored, the error is 10 px on average and up to 18 px at the edges ([figure](docs/lens_model.jpg)). That costs up to 1.7 points of accuracy and a third of the exact counts.
- **Roof-height sampling** fixed the main error source: a car in the far row half hidden behind the near-row car, and grey cars on grey asphalt.
- **Smoothing** cuts false state changes 4–28×. It is worth 1–1.5 minutes of delay. Raw per-frame accuracy is *higher* without it, because the confirmation delay counts as error.
- **Stabilisation** barely matters once smoothing is on: in a one-frame-a-minute time-lapse, each gust lasts one frame and the smoothing removes it. Without smoothing, it cuts false flips from 23.7 to 14.2 per bay-day on the windy day. It only works if frames are aligned to the frame the bays were defined on. An early version aligned to each clip's own first frame (itself swaying) and dropped to 85%.
- **The empty-lot photo is a mixed bag.** It helped on the summer day and the second car park, and hurt slightly on the winter day. It is optional.
- **MOG2 is the wrong tool for parked cars** ([figure](docs/mog2.jpg)). It models what is *usually* there, so a car parked for an hour becomes background, while a cloud passing over the lot becomes foreground.

### How much training data, and which classifier
`tools/compare_training.py`, testing on the summer and winter days:

| Classifier | Summer | Winter |
|---|---|---|
| Logistic regression, 1 training day | 97.55% | 98.15% |
| Logistic regression, 2 days | 98.40% | 98.92% |
| Logistic regression, 3 days | **98.65%** | 98.93% |
| MLP (32), 3 days | 98.15% | 99.34% |
| MLP (64-32), 3 days | 98.46% | **99.39%** |
| Gradient boosting, 3 days | 97.83% | 99.29% |

More days of training help most. With one day, every non-linear model overfitted badly: in development, MLPs got 94.7–96.7% on the winter day against 98.4% for logistic regression. With three days, they win on the winter day, which resembles a training day, and lose on the summer day. Logistic regression is the most consistent and is kept.

### By condition (full system, bay-frames right in those frames)

| Condition | Summer | Winter |
|---|---|---|
| People in view | 98.8% | 99.0% |
| Car moving in an aisle | 98.0% | 98.5% |
| Car half-way into a bay | 96.9% | 97.3% |
| Low sun (before 09:00 / after 16:00) | 97.6% | 98.3% |

![occupancy over a day](docs/occupancy_day2.png)

*The summer test day: detected occupancy (red) against the truth (dashed), and the timeline per bay. The visible error is around 18:00–18:30: long sunset shadows across empty bays read as cars.*

## Known limitations
- **All numbers are on rendered data.** The cars are shaded boxes, and real cars have far more varied looks, plus reflections, rain and night lighting. To measure on real photos, convert PKLot with `tools/pklot_to_lot.py`, train on one day and test on another. PKLot is about 12,000 labelled photos from 3 real car parks, sunny, cloudy and rainy. Also record your own campus car park and label a day.
- **Dusk and night.** After sunset the frames get dark and noisy, and the renderer has no street lights. The worst hour of each test day is the one around sunset.
- **Long shadows** across empty bays at a low sun cause false "occupied", as do **cars parked over the line** for the neighbouring bay. That neighbour is "free" in the truth, but no one can use it.
- **Labels are needed** for the classifier: about one frame every 10 minutes for 1–3 days, under varied weather and times of day. The baselines need none, but they are not good enough.
- **One camera, fixed.** A camera that is moved needs `define_lot.py` again (5 minutes with the saved reference points). Big trucks or vans can hide whole bays from any single viewpoint.

## Reproduce
```bash
python tools/make_carpark.py --seed 1 --out data/day1                                   # training days
python tools/make_carpark.py --seed 5 --season summer --out data/day4 --no-calib
python tools/make_carpark.py --seed 6 --season winter --shake 1.5 --out data/day5 --no-calib
python tools/make_carpark.py --seed 2 --season summer --out data/day2 --no-calib         # test days
python tools/make_carpark.py --seed 3 --season winter --shake 2 --out data/day3 --no-calib
python tools/make_carpark.py --seed 7 --shake 5 --out data/day6_windy --no-calib
python tools/make_carpark.py --seed 4 --site 1 --out data/site1                         # another car park
python calibrate_camera.py data/day1/calib -o out/camera.json
python define_lot.py --camera out/camera.json --points data/day1/reference_points.json \
       --layout data/day1/layout.json --frame data/day1/first.jpg -o out/lot.json
python define_lot.py ... --ignore-distortion -o out/lot_nodist.json                      # ablation
python calibrate_camera.py data/site1/calib -o out/camera_site1.json
python define_lot.py --camera out/camera_site1.json --points data/site1/reference_points.json \
       --layout data/site1/layout.json --frame data/site1/first.jpg -o out/lot_site1.json
python train.py data/day1 data/day4 data/day5 --lot out/lot.json -o models/occupancy.json
python evaluate.py data/day2 data/day3 data/day6_windy --lot out/lot.json --lot-nodist out/lot_nodist.json
python evaluate.py data/site1 --lot out/lot_site1.json
python tools/compare_training.py --lot out/lot.json --train data/day1 data/day4 data/day5 --test data/day2 data/day3
```
Full outputs: `docs/eval_site0.txt`, `docs/eval_site1.txt`, `docs/compare_training.txt`.

## Project layout
```
calibrate_camera.py     chessboard -> camera.json (K, distortion), with coverage check
define_lot.py           ground points + bay layout -> lot.json (pose via solvePnP) + check image
train.py                labelled clip(s) -> models/occupancy.json (logistic regression + baseline thresholds)
parking_monitor.py      clip -> annotated video, occupancy.csv, occupancy.png, summary.json
evaluate.py             accuracy, F1, exact counts, false flips, latency + ablations, by condition
parking/camera.py       pinhole + distortion camera, look-at, pose from ground points
parking/lot.py          bays (metres or image quads), canonical patches at any height
parking/occupancy.py    features, logistic regression (JSON), MOG2 baseline, hysteresis
parking/stabilize.py    phase-correlation sway compensation
parking/pipeline.py     feature extraction, empty-photo vetting, drawing, log, summary, chart
tools/make_carpark.py   synthetic days with ground truth (+ chessboard photos, reference points)
tools/pklot_to_lot.py   PKLot XML -> lot.json + labels + frame folder
tools/compare_training.py  training-set size and classifier comparison
tools/figures.py        README figures
models/occupancy.json   the trained model (3 simulated days)
samples/                calibration photos, reference points, layout, a 3-hour clip, outputs
```

## Second set of results

New inputs: a new summer morning in the car park, 08:00-11:00, one frame every 2 minutes (seed 2026). They were run through the same command as the sample demo.
The inputs are in `results_set2/inputs/` and every output is in `results_set2/out/`.

![second set of results](docs/results_set2.jpg)

The program's own summary of this run:

```
vs truth: 97.40% of bay-frames right
91 frames in 10.6 s; peak 17/30 at 09:16, mean occupancy 45%
-> results_set2/out/day/ (annotated.mp4, occupancy.csv, occupancy.png, summary.json)
```
