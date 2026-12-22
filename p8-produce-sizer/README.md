# Photogrammetric Fruit & Produce Sizer

Measure every tomato or date in one phone photo, in millimetres, next to an ID-1 card (or a printed marker). Then grade the fruit by size and by ripeness colour.

CSE381 Computer Vision, Tier 2 project 8.

![pipeline](docs/pipeline.jpg)

**Result.** The usual method traces the fruit's outline and maps it onto the table with the card's homography. For round fruit this is systematically wrong: it measures tomatoes **6 mm too long from overhead and 12 mm too long from a 25–35° angle**.

This project instead models each fruit as an ellipsoid sitting on the table and fits its *projected outline* to the photo, using the calibrated camera. Length error drops to **0.5–0.7 mm for tomatoes and 0.4–0.6 mm for dates**, and the size grade is right for **94–99%** of fruit (naive: 29–88%).

| Brief asks for | Where |
|---|---|
| One-time camera calibration | `calibrate_camera.py`: chessboard → K + lens distortion, with a frame-coverage check |
| Produce on a plane with a known reference object | ID-1 card (85.6 × 54 mm), found automatically, with corners refined to sub-pixel. A printed ArUco marker is the alternative for white surfaces (`tools/make_marker.py`). |
| Segment the produce (Otsu / GrabCut) | Table colour model → threshold → touching fruit split by watershed → GrabCut refinement per fruit |
| Back-project to real-world size via the calibrated plane | The naive version (homography onto the table) **and** an ellipsoid fit through the camera model (quadric → conic). Both are reported, so you see the difference. |
| Stretch: ripeness / grade by colour | Ripeness stages (tomato: green → turning → light red → red; date: khalal → rutab → tamar) from colour after white balance on the reference. Size grades, volume and estimated weight. |
| Extra | Synthetic photos with exact truth, an evaluation with ablations, a height-assumption sensitivity check, and detection of merged fruit |

## Quick start

```bash
pip install -r requirements.txt

python calibrate_camera.py samples/calib -o out/camera.json            # once per phone (sample: same as samples/camera.json)
python size_produce.py samples/photos/tomato_oblique.jpg samples/photos/tomato_001.jpg --kind tomato \
                       --camera samples/camera.json -o out/tomatoes
python size_produce.py --folder my_dates/ --kind date --camera out/camera.json -o out/dates
python size_produce.py samples/photos/tomato_paper_aruco.jpg --kind tomato --camera samples/camera.json \
                       --reference aruco -o out/aruco                  # white surface: printed marker
python -m pytest -q tests
```

Outputs:
- per photo: `<name>_sized.jpg` (outline coloured by ripeness, fitted outline in green, size, grade, weight) and `<name>.json`
- per batch: `fruit.csv` (one row per fruit, including the naive size for comparison) and `summary.png` (size histogram with the grade limits, plus counts per ripeness stage)

Results for the sample photos are in `samples/output*/`.

**Taking the photo:**
- The whole card (or marker) must be in view, lying flat on the same table as the fruit.
- Any phone tilt up to about 35° is fine.
- Use a surface whose colour differs from the fruit. On white paper, use the printed marker: `tools/make_marker.py` makes a 40 mm one; print it at 100%.
- Keep fruit from hiding each other, and keep them away from the frame edge.

## How it works

1. **Calibration** (once per phone, zoom fixed).
   - Chessboard photos go through `calibrateCamera`, with k3 fixed. The tool warns if the photos didn't cover the frame.
   - On the sample phone: fx = 1350.7 (true 1350), k1 = −0.0995 (true −0.100), RMS 0.07 px.
2. **The reference.**
   - Card-shaped quadrilaterals come from several edge maps: grey levels, a colour map, and a large grey *closing* that fills the card's printed stripe. Without that closing, a stripe as dark as the table splits the card into two thin rectangles.
   - Each candidate gets sub-pixel corners and `solvePnP` (IPPE). It is accepted only if the corners fit an 85.6 × 54 mm rectangle within 2.5 px *and* the camera ends up 8–150 cm above the table.
   - Wood grain and table edges make plenty of rectangles. Before this check, 4 of the 60 tomato test photos got a wrong card, and so wrong sizes for every fruit in them.
   - The ArUco option uses `cv2.aruco` with sub-pixel corners and `SOLVEPNP_IPPE_SQUARE`.
3. **Segmentation.**
   - Model the table from the photo's border band and a ring around the reference: its *chromaticity* (colour with brightness divided out, Mahalanobis distance) and a smooth brightness surface.
   - A pixel is fruit if its chromaticity is well outside the table's own spread (3× the 99.9th percentile), or if it is much darker or brighter than the table there. Soft shadows keep the table's chromaticity and are only somewhat darker, so they stay table.
   - The threshold comes from the table, not from Otsu. With red and green fruit in the photo, Otsu splits the fruit from *each other* and drops the yellowish ones (measured: table up to 1.5, turning tomatoes 14–21, Otsu cut at 27).
   - Touching fruit are split by a watershed on the distance transform, with h-maxima markers. Then each fruit is refined by GrabCut seeded from its mask.
4. **Sizing.**
   - Each fruit is an ellipsoid resting on the table: semi-axes a, b, and height c = r·min(a, b), with r = 0.83 for tomatoes and 0.92 for dates.
   - Its outline in the image is the conic C with C\* = P Q\* Pᵀ (Hartley & Zisserman 8.3). `least_squares` adjusts (x, y, yaw, a, b) to minimise the Sampson distance of the photographed outline to that conic.
   - Outline points against a touching neighbour are left out, and so is the frame edge.
   - The starting point is the naive estimate, with its centre moved back toward the camera to undo the height shift.
5. **Merged fruit.** A region whose outline fits no ellipsoid (RMS > 3 px) is often two fruit, one partly behind the other in a tilted view. It is force-split and kept split only if the pieces fit clearly better. Otherwise it is flagged "check".
6. **Ripeness.**
   - The white of the card (or the marker's margin) gives per-channel gains that cancel the light's colour.
   - Features per fruit: median L\*, a\*, b\*, hue and chroma, with highlights and deep shadow dropped.
   - Classifier: nearest centroid per stage, learned from labelled photos with `train_ripeness.py` and stored as JSON.
7. **Grades.**
   - Tomato size classes by largest diameter: 47 / 57 / 67 / 82 / 102 mm.
   - Date classes: S/M/L/XL by length, with limits at 30 / 40 / 50 mm.
   - Volume is that of the fitted ellipsoid. Weight = volume × density (tomato 0.95, date 1.25 g/cm³), which is *not validated*.
   - All of these are editable in `produce/sizer.py`.

![why naive fails](docs/why_naive_fails.png)

## Results

`tools/make_produce.py` ray-casts photos of tomatoes (oblate, 38–100 mm wide, height/width 0.74–0.92) and dates (prolate, 26–58 mm long, height/width 0.85–1.0):
- **Look:** diffuse + specular shading, calyx, blush, wrinkles, soft shadows.
- **Tables:** five kinds (white paper, wood, blue cloth, slate, kraft paper).
- **Light:** four illuminants (warm, daylight, fluorescent, shade).
- **Camera:** a calibrated phone with barrel distortion, 30–48 cm above the table, tilted 0–35°, any rotation.
- **Truth:** every fruit's true size, ripeness stage and silhouette.

The ripeness centroids were learned on two training sets. Every number below is from six other sets.

| Test set | Reference found | Fruit found (recall / precision) | Length error, **fit** | Length error, naive | Grade right, **fit** / naive | Ripeness |
|---|---|---|---|---|---|---|
| Tomatoes, tilt 0–15° (224) | 23/30 card | 97.6% / 94.8% | **0.46 mm** | 6.13 mm (+6.1) | **99.4%** / 59.5% | 96.9% |
| Tomatoes, tilt 20–35° (222) | 25/30 card | 93.9% / 88.5% | **0.67 mm** | 11.81 mm (+11.8) | **94.7%** / 28.8% | 97.6% |
| Dates, tilt 0–15° (217) | 22/30 card | 100% / 98.1% | **0.61 mm** | 1.74 mm | **94.3%** / 88.0% | 96.2% |
| Dates, tilt 20–35° (228) | 28/30 card | 100% / 99.5% | **0.37 mm** | 2.51 mm | **95.5%** / 80.5% | 90.0% |
| Tomatoes on white paper, ArUco (134) | 20/20 marker | 94.0% / 89.4% | **1.51 mm** | 10.10 mm | **95.2%** / 34.9% | 97.6% |
| Dates on white paper, ArUco (137) | 20/20 marker | 99.3% / 98.6% | **0.52 mm** | 2.68 mm | **97.1%** / 72.1% | 91.9% |

The length error is the mean absolute error, with the bias in brackets. Width error with the fit is 0.3–1.2 mm. Fruit cut by the frame edge are flagged by the tool and not scored.

![error vs tilt](docs/error_vs_tilt.png)

*Every tomato from the first two sets. The naive error grows with tilt, and with fruit height (it is much larger for tomatoes than for the flatter dates). The ellipsoid fit stays near zero.*

**The reference.**
- The card was found in **98 of 100** photos on wood, cloth, slate or kraft, and never picked wrongly (4 of the 60 tomato photos did before the camera-based check).
- A white card on white paper was found **0 of 20** times. Its edge is simply not there. The printed ArUco marker was found 40 of 40 times on white paper.

### Ablation (length error, mean absolute, mm)

| Variant | Tomatoes 0–15° | 20–35° | Dates 0–15° | 20–35° | Tomatoes paper | Dates paper |
|---|---|---|---|---|---|---|
| Full (ellipsoid fit) | **0.46** | **0.67** | **0.61** | **0.37** | **1.51** | **0.52** |
| Naive back-projection | 6.13 | 11.81 | 1.74 | 2.51 | 10.10 | 2.68 |
| Without GrabCut refinement | 1.24 | 1.84 | 1.42 | 1.15 | 1.91 | 1.27 |
| Without the lens model | 1.17 | 1.00 | 1.18 | 0.65 | 1.59 | 0.64 |

Grades without GrabCut: 85–95%. Without the lens model: 90–96%. Full: 94–99%.

**Height assumption.** The fit needs the fruit's height-to-width ratio. Re-measuring the tilted tomatoes with the assumed ratio scaled up or down (`tools/height_sensitivity.py`):

| Ratio scale | ×0.8 | ×0.9 | ×1.0 | ×1.1 | ×1.2 |
|---|---|---|---|---|---|
| Length error (mm) | 3.00 | 1.63 | 0.77 | 1.06 | 1.61 |

Even 20% off is far better than the naive 11.8 mm. To measure a variety's ratio, photograph a few of its fruit from the side once and pass `--height-ratio`.

**Ripeness.** Whether the white-balance step helps depends on the fruit:
- Tomatoes: 84–92% → 97–98% with it.
- Dates: unchanged, or slightly worse on white paper (97.1% → 91.9%).

The remaining errors are almost all neighbouring stages: light red ↔ red for tomatoes, khalal ↔ rutab for dates. A rutab date is by definition half khalal, so these errors are expected.

**What else was tried:**
- **Otsu on the colour distance** dropped yellowish tomatoes, as described in How it works.
- **Watershed on the plain mask** cut fruit in random places. Flooding the distance transform cuts at the neck.
- **Whole-photo GrabCut** (`grow=True` in `segment.foreground`) recovered more fruit pixels on kraft and wood, but produced more fragments, so it gave no net gain in counts. It is off by default.

## Known limitations
- **All numbers are on rendered fruit.** Real tomatoes are lobed and real dates are curved and wrinkled. The ellipsoid model then gives the size of the best-fitting ellipsoid. That is fine for grading, but check on your own fruit: measure 20 with calipers and compare.
- **Fruit hidden behind fruit.** In steep views, a small fruit behind a large one can merge with it. The re-split recovers some cases and flags the rest. Precision in the clutter sets is 88–89%.
- **Colour-alike backgrounds.** A turning tomato on kraft paper or wood is close to the table's colour, and is the main remaining cause of missed tomatoes. Use a contrasting surface, which is easy with the marker.
- **A white card on white paper** cannot be found. Use `--reference aruco`.
- **Weight** comes from volume × an assumed density. It is not checked against real weighings.
- Ripeness centroids learned on rendered colours will need relearning on real photos, with `train_ripeness.py` and about 20 labelled fruit per stage.

## Reproduce
```bash
python tools/make_produce.py --calib --seed 99 --out data/calib
python calibrate_camera.py data/calib -o out/camera.json
python tools/make_produce.py --kind tomato --n 30 --seed 10 --tilt 0 35 --out data/tomato_train
python tools/make_produce.py --kind date   --n 30 --seed 11 --tilt 0 35 --out data/date_train
python tools/make_produce.py --kind tomato --n 30 --seed 1 --tilt 0 15  --out data/tomato_top
python tools/make_produce.py --kind tomato --n 30 --seed 2 --tilt 20 35 --out data/tomato_oblique
python tools/make_produce.py --kind date   --n 30 --seed 3 --tilt 0 15  --out data/date_top
python tools/make_produce.py --kind date   --n 30 --seed 4 --tilt 20 35 --out data/date_oblique
python tools/make_produce.py --kind tomato --n 20 --seed 5 --tilt 0 35 --reference aruco --table paper --out data/tomato_paper_aruco
python tools/make_produce.py --kind date   --n 20 --seed 6 --tilt 0 35 --reference aruco --table paper --out data/date_paper_aruco
python train_ripeness.py data/tomato_train data/date_train -o models/ripeness.json
python evaluate.py data/tomato_top data/tomato_oblique data/date_top data/date_oblique \
                   data/tomato_paper_aruco data/date_paper_aruco --camera out/camera.json
python tools/height_sensitivity.py data/tomato_oblique --camera out/camera.json
python tools/figures.py --camera out/camera.json --sets data/tomato_top data/tomato_oblique --out docs
```
Full output: `docs/eval.txt` (with confusion matrices) and `docs/height_sensitivity.txt`.

## Project layout
```
calibrate_camera.py     chessboard photos -> camera.json
size_produce.py         photos -> annotated images, per-photo JSON, fruit.csv, summary.png
train_ripeness.py       labelled photos -> models/ripeness.json (nearest-centroid colours)
evaluate.py             detection, size error (fit vs naive), grades, ripeness + ablations
produce/geometry.py     camera, table homography, ellipsoid quadric -> image conic, Sampson distance
produce/card.py         card candidates, sub-pixel corners, pose (IPPE)
produce/reference.py    card or ArUco -> pose, with the shape/height check
produce/segment.py      table chromaticity + brightness model, splitting, GrabCut
produce/measure.py      outline points, naive size, ellipsoid fit
produce/ripeness.py     white balance on the reference, colour features, classifier
produce/sizer.py        the pipeline, merged-fruit re-split, grades, volume, weight
tools/make_produce.py   synthetic photos with exact sizes (+ chessboard photos)
tools/make_marker.py    printable ArUco marker at an exact size
tools/height_sensitivity.py, tools/figures.py
models/ripeness.json    the trained colour model
samples/                calibration photos, camera.json, 5 photos with truth, outputs, aruco_40mm.png
```
