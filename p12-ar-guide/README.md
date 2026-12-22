# AR Museum & Campus Exhibit Guide

CSE381 Computer Vision, Project 12 (Tier 2). Point a camera at an exhibit's marker and its
information card appears on the wall beside it, in perspective, and stays there as you move.
Five exhibits, each with its own card: four with ArUco markers and one recognised from its
printed label alone (no special pattern).

![annotated frames from the two test tours](docs/frames.jpg)

*Top: tour 1. Bottom: the hard tour (motion blur, a passer-by). The yellow outline is the
detected anchor, the axes show its pose, the bar at the bottom shows what is in view and how far away.*

The pipeline follows the brief: one-time camera calibration → detect a known planar marker
(ArUco, or a custom printed marker via homography) → solvePnP for the pose → a 2D information
card anchored to the marker. Stretch goal (several markers, each with its own content): done.
Three additions, each measured below:

- **ECC refinement of the printed label.** The feature homography alone puts its corners
  about 5 px off; aligning the whole label image brings that to about 1 px.
- **Two-hypothesis pose tracking.** A planar marker has two plausible poses. Following both
  removes most of the overlay "flips" (13 → 1 events on the hard tour).
- **Optical-flow carry-over** through detection dropouts. While panning on the hard tour
  the card error falls from 40 px to 8 px, instead of the card freezing on screen.

## Quick start

```bash
pip install -r requirements.txt
python tools/make_tour.py --calib --seed 5 --out data/calib            # chessboard photos (~5 s)
python calibrate_camera.py data/calib --square 0.03 -o out/camera.json
python tools/make_tour.py --seed 1 --out data/tour1                     # a 28 s museum walk (~100 s)
python ar_guide.py data/tour1/tour.mp4 --exhibits data/tour1/exhibits.json \
       --calib out/camera.json -o out/tour1_ar.mp4
```

The guide prints a visit summary and writes the annotated video plus a per-frame JSON log
(every detection and pose):

```
847 frames in 33.0 s (25.7 fps)
  Desert Light           (aruco:3):    5.5 s on screen, first at 0.0 s, 1 visit(s)
  Nile Delta, Aerial     (aruco:7):   10.4 s on screen, first at 4.9 s, 1 visit(s)
  Egyptian Glass         (image:label_glass):   7.4 s on screen, first at 6.2 s, 2 visit(s)
  ...
```

No time to render a tour? `samples/` has a 10 s raw clip, its exhibits and the camera
calibration, so this runs straight after unzipping:

```bash
python ar_guide.py samples/tour1_clip.mp4 --exhibits samples/exhibits/exhibits.json \
       --calib samples/camera_tour.json -o out/clip_ar.mp4
```

Other inputs: `--camera 0 --show` for a live webcam, or a folder of photos (each photo is
handled on its own). `samples/demo_tour1.mp4` and `samples/demo_tour2_hard.mp4` are short
annotated clips.

## Use it on your own exhibits

The brief's data is your own video of printed markers and labels around campus:

1. **Calibrate the phone once.** Print a chessboard with 9 × 6 inner corners. Take 15–20
   photos with the phone in the *same video mode* you will record in: vary the distance and
   tilt, and put the board in the corners of the frame too. Then run
   `python calibrate_camera.py photos/ --square <square size in m> -o out/camera.json`.
   - The script prints the RMS error (expect 0.2–0.5 px on a real phone) and warns if the
     board never reached the frame edges.
   - If the video turns out to be a different resolution, the guide rescales the
     intrinsics. If it has a different aspect ratio, it warns you, since that usually means
     a crop, and you should recalibrate.
2. **Print the markers** with `python tools/print_markers.py 3 7 12 21 --size-mm 100`.
   - Print at 100 % (actual size), then check the 50 mm bar with a ruler.
   - Put the measured size in `exhibits.json`; any error there scales every distance.
   - Keep the white border.
3. **Describe the exhibits** in `exhibits.json` (`samples/exhibits/exhibits.json` is a complete example):
   ```json
   "aruco:7":           {"title": "Nile Delta, Aerial", "lines": ["Acrylic, 2021.", "..."],
                         "colour": [60, 150, 60], "size_mm": 100},
   "image:label_glass": {"title": "Egyptian Glass", "lines": ["..."], "colour": [60, 40, 120],
                         "image": "label_glass.png", "width_mm": 210, "height_mm": 148}
   ```
   For an image anchor, use a straight, flat scan or photo of the printed label, sized in mm
   as printed. Optional keys per exhibit: `card_mm` (default 240 × 148), `gap_mm`, `card_offset_mm`.
4. **Record and run:**
   `python ar_guide.py walk.mp4 --exhibits exhibits.json --calib out/camera.json -o out/walk_ar.mp4`.
   - Rule of thumb from the measurements below: a marker is found most of the time from
     about 30 px on screen (every time above 120 px); a printed label needs about 120 px.
   - With a 100 mm marker and a phone's f ≈ 1100 px, that is up to about 1.8 m from the
     marker for a solid 60 px (side ≈ f · size / distance).
   - If the cards look jittery on your footage, try `--smooth`. To check, film 10 s with the
     phone resting on a table: the poses in the log should then barely move.

## How it works

| Step | Method | Why this choice |
|---|---|---|
| Calibration | `cv2.calibrateCamera` on chessboard corners; k3 fixed unless `--k3` | k3 mostly fits noise and extrapolates badly at the frame edges |
| ArUco anchors | `DICT_4X4_50`, `ArucoDetector` with sub-pixel corner refinement | exact ids; sub-pixel corners halve the card error (table below) |
| Image anchors | ORB (reference at 400 px, 10 pyramid levels) → ratio test → RANSAC homography → **ECC** alignment (`findTransformECC`, homography model) | The reference at its full 840 px never matched labels 120–250 px wide in the frame (21 % → 73 % found). The ORB homography rests on a few clustered inliers (~5 px corner error); ECC aligns every pixel of the label (~1 px). |
| Label tracking | When ORB misses the label, ECC is started from the last frame's homography; kept only at correlation ≥ 0.95 | It aligns to the reference each time, so it cannot drift. The threshold was chosen on tour 1 so it adds no wrong detections. |
| Pose | `solvePnPGeneric` with IPPE_SQUARE (ArUco) / IPPE (labels): both solutions | A planar target seen small or tilted has two poses that fit almost equally well (see below). |
| Ambiguity | Two-hypothesis tracking: solutions matched to two branches by rotation; each branch sums its squared reprojection error with decay 0.9; the lower sum is shown | Taking the best fit per frame flips between the poses. The simpler rule "take the solution nearest the last pose" (tried first) sticks to the wrong branch once it is on it: wrong 57 % of the time in one simulated case, worse than no rule at all. Summing error over time settles on the true pose. |
| Dropouts | Frame-to-frame homography from Lucas–Kanade flow (half size, forward–backward check, RANSAC) carries the last corners of a lost anchor, for up to 15 frames | A hand-held pan is mostly a rotation, which moves every image point by one homography; on a wall, any camera motion does. Holding the last pose instead leaves the card frozen while the wall moves. |
| Card | A 240 × 148 mm rectangle in the marker's plane, above the marker; its 3D corners are projected with the pose (lens distortion included) and the card image is warped into them | It sits on the wall like a real label: it shrinks with distance and foreshortens with the viewing angle. It fades out over 6 frames once the anchor is lost. |
| Smoothing | Optional One-Euro filter (translation and quaternion) with `--smooth` | Off by default: see *Smoothing* below |

## Results

**Test data.** Ground truth for a hand-held camera's pose is impossible to measure by hand,
so the evaluation uses rendered tours with the exact camera pose for every frame
(`tools/make_tour.py`).

- **The scene:** a 5 m museum wall with four paintings, each with a 100 mm ArUco marker, and
  a 210 × 148 mm exhibit label. The markers hang ±3° crooked.
- **The camera:** a phone-like lens (f = 1120 px, barrel distortion k1 = −0.12), 1280 × 720
  at 30 fps.
- **The walk:** the visitor walks along the wall, stops, steps close (0.45–2.3 m) and looks
  from the side. Hand shake and walking bob throughout, motion blur on pans, exposure drift,
  vignetting, noise, MPEG-4 compression, and a passer-by who crosses the picture twice.
- **Three tours of ~28 s (~850 frames) each:**
  - **tour 1** is the development tour: every parameter choice was made on it;
  - **tour 3** is a held-out walk of the same kind;
  - **tour 2 (hard)** is held out, with 1.6× steeper side views, 2× shake and 2.2× motion blur.

**Metrics** (`evaluate.py`):

- **card error:** mean distance between where the card's corners are drawn and where they should be (px).
- **panning:** card error in frames where the true card moves more than 15 px per frame.
- **jitter:** frame-to-frame card movement that the camera did not make, in nearly still frames.
- **flip events:** times the shown rotation jumps more than 30° away from the truth.
- **coverage:** share of in-view, unoccluded frames that show a card.

### Build-up and ablations

Card error (median / 95th percentile, px):

| variant | tour 1 (dev) | tour 3 | tour 2 (hard) |
|---|---|---|---|
| A minimal: label by ORB alone, best-fitting PnP pose, last pose held | 1.15 / 30.1 | 1.38 / 25.9 | 13.68 / 102.9 |
| B + ECC refinement and tracking of the label | 1.07 / 9.4 | 1.15 / 13.5 | 13.89 / 103.2 |
| C + two-hypothesis disambiguation | 1.07 / 9.4 | 1.15 / 11.9 | 13.71 / 102.4 |
| **D + optical-flow carry-over = the guide** | **1.10 / 5.2** | **1.17 / 9.2** | **4.14 / 50.3** |
| guide + light One-Euro (`--smooth`) | 1.29 / 5.0 | 1.26 / 9.1 | 4.41 / 49.4 |
| guide + textbook One-Euro (1 Hz, β 0.02) | 4.91 / 11.5 | 3.88 / 12.2 | 8.88 / 49.5 |
| guide, iterative PnP (one solution) | 1.09 / 5.2 | 1.17 / 10.2 | 4.23 / 51.7 |
| guide, no sub-pixel corners | 2.04 / 9.4 | 1.95 / 12.8 | 6.83 / 51.6 |
| guide, no calibration (f = 0.78 × width assumed) | 2.25 / 6.3 | 2.72 / 10.8 | 5.20 / 51.4 |
| guide, true camera (oracle) | 1.10 / 5.2 | 1.17 / 9.2 | 4.15 / 50.4 |

The other measures (each cell is tour 1 / tour 3 / tour 2 hard):

| variant | panning (px) | jitter (px) | flip events | rotation error (°) | distance error (%) | coverage |
|---|---|---|---|---|---|---|
| A minimal | 3.2 / 8.4 / 40.2 | 1.63 / 1.86 / 2.54 | 8 / 25 / 13 | 0.72 / 0.87 / 4.48 | 0.2 / 0.3 / 1.6 | 90.0 / 94.6 / 62.3 % |
| B + ECC on the label | 2.1 / 2.9 / 40.2 | 1.07 / 1.08 / 2.54 | 2 / 12 / 13 | 0.48 / 0.50 / 4.26 | 0.1 / 0.2 / 1.5 | 90.1 / 95.4 / 63.0 % |
| C + two-hypothesis | 2.1 / 2.5 / 40.0 | 1.07 / 0.94 / 2.21 | 1 / 3 / 1 | 0.48 / 0.50 / 4.14 | 0.1 / 0.2 / 1.5 | 90.1 / 95.4 / 63.0 % |
| **D the guide** | **2.4 / 3.6 / 8.3** | **1.23 / 0.94 / 2.08** | **0 / 3 / 2** | **0.50 / 0.51 / 3.31** | **0.2 / 0.2 / 1.2** | **93.5 / 97.1 / 73.2 %** |
| guide + `--smooth` | 2.6 / 3.7 / 7.8 | 1.03 / 0.80 / 1.57 | 0 / 3 / 2 | 0.49 / 0.50 / 3.21 | 0.2 / 0.2 / 1.2 | same as D |
| guide + textbook One-Euro | 8.8 / 9.8 / 14.0 | 1.80 / 1.40 / 1.75 | 0 / 2 / 2 | 1.11 / 1.04 / 3.12 | 0.4 / 0.5 / 1.3 | same as D |
| guide, iterative PnP | 2.4 / 4.0 / 8.1 | 1.23 / 1.06 / 2.56 | 1 / 11 / 14 | 0.51 / 0.61 / 3.27 | 0.1 / 0.2 / 1.2 | same as D |
| guide, no sub-pixel | 6.4 / 8.6 / 11.7 | 1.50 / 1.06 / 2.71 | 0 / 2 / 4 | 1.03 / 0.94 / 5.45 | 0.4 / 0.5 / 2.0 | same as D |
| guide, no calibration | 3.4 / 6.0 / 9.0 | 1.26 / 0.98 / 2.03 | 0 / 3 / 2 | 0.91 / 0.94 / 3.39 | 9.9 / 10.0 / 10.0 | same as D |

![build-up A to D on the three tours](docs/buildup.png)

What each step buys:

- **Calibration.** It recovers the lens almost exactly: fx 1118.8 vs 1120 px, k1 −0.120 vs
  −0.12, RMS 0.09 px. A real phone gives 0.2–0.5 px.
  - Without calibration, distances are 10 % off: the field-of-view guess has the focal length
    wrong by that much.
  - The card error doubles (1.1 → 2.3 px). Still usable for a demo, but not for measuring
    anything.
- **Sub-pixel corners** halve the card error (2.0 → 1.1 px) and the rotation error.
- **ECC on the label** cuts its corner error from 4.9 to 1.1 px (median). The label's pose
  then flips far less: on tour 3, flip events fall from 25 to 12.
- **Two-hypothesis tracking** removes most flips: 12 → 3 on tour 3 and 13 → 1 on the hard
  tour. Iterative PnP is as accurate when it is right, but it has no second solution to
  compare against and flips as often as the minimal pipeline (11 / 14 events).
- **Optical-flow carry-over** matters when the detector loses the marker. On the hard tour:
  - median card error 13.7 → 4.1 px, and 40 → 8.3 px while panning;
  - coverage 63 → 73 %;
  - the passer-by is bridged on tours 1 and 3 (100 % of occluded frames keep their card).

  On the easy tours it mainly fills gaps (coverage +3.4 and +1.7 points).

![card error over time on the hard tour](docs/timeline.png)

*The orange line freezes at the last pose and drifts up to 100 px during each dropout (grey).
The blue line is carried by the flow and stays at a few pixels.*

### Detection: ArUco vs the printed label

| | ArUco, tour 1 / 3 / 2 hard | printed label, tour 1 / 3 / 2 hard |
|---|---|---|
| found while fully in view | 91 / 94 / 41 % | 74 / 89 / 6 % |
| … by ORB alone (no ECC tracking) | same | 73 / 79 / 6 % |
| corner error, median (px) | 0.53 / 0.55 / 1.27 | 1.08 / 1.27 / 1.03 (ORB alone: 4.9 / 4.8 / 5.3) |
| wrong detections (frames) | 0 / 0 / 0 | 1 / 6 / 2 (ORB alone: 4 / 10 / 3) |
| time per frame (ms) | 3.6–4.3 | 15–27 (ORB features + matching + ECC) |

![detection rate by viewing angle and by size on screen](docs/detection.png)

ArUco is the robust choice: it is found in 83–87 % of frames at 30–120 px on screen and in
all frames above 120 px, up to 60° off its axis, with no false detections. Most misses are
blurred frames during pans. The printed
label needs no special pattern, at a price:

- it needs about 120 px on screen (it was found in 0 of 23 frames at 60–120 px);
- it is 4–7× slower;
- its repeated letters and ornaments make feature matching ambiguous.

On the hard tour, motion blur defeats both detectors most of the time (ArUco 41 %, label
6 %), which is exactly where the carry-over earns its keep: ArUco cards are still shown in
88 % of those frames.

### Smoothing: measured, and off by default

![jitter vs lag for 20 One-Euro settings](docs/smoothing.png)

A textbook One-Euro setting (1 Hz, β = 0.02) makes the card *worse*: 1.1 → 4.9 px, and 2.4
→ 8.8 px while panning. The reason:

- a hand-held camera never stops moving, so any low-pass filter lags behind the real motion;
- with sub-pixel corners the raw per-frame pose has little noise to remove.

Of the 20 settings tried on tour 1, the best ("light": 3 Hz, β 0.3, rotation β 30) tied
with no filter on error + jitter. So the default stays off, and `--smooth` enables the
light setting. On the held-out tours it cuts jitter by 16–25 % for 0.1–0.3 px more median
error. Real footage is noisier than these renders (rolling shutter, autofocus,
compression), so try `--smooth` there.

**Speed** on 2 CPU cores, 1280 × 720, including video decoding and encoding: 26–35 fps over
the whole tours, about 16 fps while the printed label is in view. Per frame:

| ArUco | label (ORB + ECC) | optical flow | pose tracking | drawing |
|---|---|---|---|---|
| 3.6–4.3 ms | 15–27 ms | 4.6–5.5 ms | 0.2 ms | 2 ms |

Drawing was 11 ms until the card was warped and blended inside its bounding box only, instead
of over the whole frame.

## Known limitations

- **Measured on rendered video only.**
  - The tours are flat textures warped onto planes: no rolling shutter, autofocus hunting,
    glare on laminated labels, or real lighting.
  - The pipeline has not been measured on real footage here. Expect real numbers to be worse,
    calibration in particular (0.09 px RMS here vs 0.2–0.5 px on a phone).
  - The brief's data (your own campus video) is what the demo should use. The tests and the
    evaluation check the method against exact truth.
- **Heavy motion blur defeats detection.** ArUco is found 41 % of the time on the hard tour,
  the label 6 %. The carry-over bridges at most 15 frames (0.5 s). After that the card fades
  out, and a held card is wrong while the camera moves (47 px median in the 10 % of hard-tour
  frames where the flow also failed).
- **Fresh detections in strong blur are biased.** A smeared square's corners round off. On
  the hard tour 17 % of fresh detections put the card more than 10 px off (95th percentile
  18 px). The guide's overall 95th percentile there (50 px) comes mostly from the held frames
  above.
- **The IPPE ambiguity is not always solvable.** For a small marker seen almost head-on
  (tilt under ~10°), the two poses lie within each other's noise. No choice rule can tell
  them apart; there the card wobbles by a few degrees instead of flipping.
- **The carry-over assumes a plane or a rotation.** Walking sideways past a building facade
  with real depth (balconies, columns) violates the single-homography assumption, and the
  carried card will slide. It is limited to 15 frames for that reason.
- **The printed label must match its reference:** same design, printed flat. A different
  edition of the label, or a curved one (a label on a glass case), will not match. Labels
  with large repeated patterns match poorly.
- **2D cards only.** The card is a flat image in the marker's plane, as the brief asks. There
  are no 3D models and no occlusion of the card by real objects in front of it.
- **The smoothing default was chosen on rendered data.** Real camera noise may favour `--smooth`.

## Reproduce

```bash
python tools/make_tour.py --calib --seed 5 --out data/calib
python calibrate_camera.py data/calib --square 0.03 -o out/camera.json
python tools/make_tour.py --seed 1 --out data/tour1                    # each tour ~100 s
python tools/make_tour.py --seed 2 --hard --out data/tour2
python tools/make_tour.py --seed 3 --out data/tour3
python evaluate.py data/tour1 data/tour2 data/tour3 --calib out/camera.json --out out/eval   # ~3 min
python evaluate.py data/tour1 --calib out/camera.json --sweep --out out/eval                # ~1 min
python ar_guide.py data/tour1/tour.mp4 --exhibits data/tour1/exhibits.json --calib out/camera.json -o out/tour1_ar.mp4
python ar_guide.py data/tour2/tour.mp4 --exhibits data/tour2/exhibits.json --calib out/camera.json -o out/tour2_ar.mp4
python tools/figures.py --eval out/eval --videos out/tour1_ar.mp4 out/tour2_ar.mp4 --out docs
python -m pytest -q tests                                                                   # 13 tests, ~10 s
```

Everything is seeded, so the same commands give the same numbers (up to timing).

## Project layout

```
ar_guide.py            the guide: video / webcam / photos -> annotated output, per-frame log, visit summary
calibrate_camera.py    chessboard calibration -> camera.json
evaluate.py            detection, pose and card accuracy against the tours' ground truth; --sweep for smoothing
ar/
  camera.py            pinhole + distortion, resolution rescaling
  markers.py           ArUco and printed-image anchors (ORB + homography + ECC refinement/tracking)
  pose.py              IPPE pose, two-hypothesis tracking, optional One-Euro filter
  flow.py              optical-flow homography carry-over through dropouts
  render.py            the information card in the marker's plane
tools/
  make_tour.py         rendered museum walks with exact camera poses; chessboard photos; exhibit assets
  print_markers.py     printable ArUco sheets at true size
  figures.py           README figures
tests/test_ar.py       13 tests against exact ground truth
samples/               a raw 10 s clip, annotated demo clips, exhibit assets (exhibits.json + label image),
                       the tours' calibration
docs/                  figures
```
