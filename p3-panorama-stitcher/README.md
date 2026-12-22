# Landmark & Campus Panorama Stitcher

**CSE381/CSE5635 Computer Vision · Capstone & Portfolio Catalog · Tier 1, Project 3**

Stitches a series of overlapping hand-held photos (an Egyptian landmark, the MSA campus) into one wide panorama. It works for **N images given in any order**: the left-to-right order is discovered automatically, and photos that don't belong are rejected.

![panorama](samples/landmark_panorama.jpg)
*5 shuffled shots plus 1 unrelated photo in, one 210° panorama out. Order found automatically, unrelated photo rejected, exposure differences removed.*

## What's implemented

| Brief requirement | Where |
|---|---|
| SIFT / ORB detection + matching | `panorama/features.py` (`--features sift|orb`) |
| Ratio test | Lowe's ratio test plus a symmetric (cross-check) filter |
| RANSAC homography | `panorama/geometry.py`: **written from scratch** (normalised DLT + adaptive RANSAC), tested against OpenCV |
| Inverse warping | `stitcher.inverse_warp`: every output pixel is mapped back into its source photo and sampled bilinearly |
| Multi-band **or** feather blending across 3+ images | `panorama/blend.py`: both, plus `none` for comparison |
| **Stretch:** N-image stitching with automatic pairwise-order detection | `panorama/registration.py`: all-pairs matching → verified match graph → maximum spanning tree → reference image = tree centre → chained transforms → order from panorama positions |
| Extra: rejecting photos that don't belong | Brown & Lowe inlier test + inlier-spread + scale checks |
| Extra: cylindrical projection for wide (>100°) series | focal length estimated from the homographies, automatic switch |
| Extra: exposure (gain) compensation | least-squares gains over all overlaps |
| Extra: global least-squares refinement of all transforms | SciPy, a light bundle adjustment |
| Extra: auto-crop to the largest clean rectangle | `panorama/crop.py` |
| Extra: measurable accuracy | `tools/make_views.py` + `evaluate.py` |

## Quick start

```bash
pip install -r requirements.txt

python stitch.py --folder samples/landmark_set -o pano.jpg            # 5 views + 1 distractor, shuffled names
python stitch.py --folder my_photos/ -o pano.jpg --debug dbg/          # + match figures and a layout figure
python stitch.py a.jpg b.jpg -o pano.jpg --projection plane --blend feather
python stitch.py --folder my_photos/ --compare-blending compare.jpg    # none / feather / multi-band / +gain
python stitch.py --folder my_photos/ --features orb                   # compare with ORB
python -m pytest -q tests
```

Every run prints a report (`docs/example_report.txt`): keypoints per photo, the inlier-match matrix, the spanning tree, the detected order, projection and focal length, alignment RMS, exposure gains and timings.

**Shooting tips for your own series:** turn on the spot (rotate the phone around its lens, not around your body), lock exposure if you can, and aim for **~40% overlap** with something textured in each overlap. Pure sky or sand gives too few features. Landscape orientation, 5–8 shots, is a good start.

## How it works

1. **Features.** SIFT (or ORB) on a ≤1400 px grey copy. Unless `--projection plane` is set, the copy is first warped onto a cylinder with a rough focal guess. Two shots ~40° apart then see their shared region with nearly the same shape. On the weakest development pair this raised the inliers from 13 to 24, enough to pass the trust test. Keypoints are mapped back to photo coordinates.
2. **Match every pair:** FLANN kNN, Lowe ratio 0.75, then keep only symmetric matches.
3. **Hand-written RANSAC homography:** 4-point normalised DLT samples (degenerate samples skipped), adaptive iteration count N = log(1−p)/log(1−wᴷ), then refit on all inliers.
4. **Is the overlap real?** A pair is trusted only if
   - inliers > 8 + 0.3 × matches (Brown & Lowe), **and**
   - the inliers spread over ≥ 3% of each photo. One identical road sign in two unrelated photos gives dozens of inliers packed into a tiny area, as the test set shows. **And**
   - the homography keeps scale near 1 inside the overlap (same zoom).
5. **Ordering = graph problem.** Photos are nodes and trusted pairs are edges weighted by inliers. A **maximum spanning tree** (Kruskal) keeps the strongest links. Photos outside the largest connected group are reported as discarded. The **reference** is the tree's centre (fewest hops to every photo, so the least accumulated error). Transforms are chained outward from it by breadth-first search. The final left-to-right order is read off the panorama positions.
6. **Projection.** The focal length is estimated from each tree homography (Szeliski & Shum's rotation-homography constraint, median over pairs). If the shots span more than ~100°, the matched points are mapped onto a **cylinder** and the transforms are re-estimated there with an affine model. A flat plane can't show 180° and stretches badly long before that.
7. **Global refinement.** All transforms are adjusted together with SciPy least squares (Huber loss), so every inlier match lands on the same panorama pixel. For a single row of photos the tree chain is already consistent, so the gain is small. It matters once photos overlap in loops (a 360° panorama, or a grid of photos).
8. **Inverse warping.** For every canvas pixel inside a photo's bounding box, compute where it comes from (inverse transform, then inverse cylinder mapping) and sample it with `cv2.remap`. This leaves no holes, unlike forward warping.
9. **Gain compensation** (Brown & Lowe 2007). Solve a small linear system for one gain per photo so that overlaps have equal mean brightness.
10. **Blending.**
    - *Feather:* each photo is weighted by its distance to its own border.
    - *Multi-band:* each pixel goes to the photo whose centre is nearest. Every image gets a Laplacian pyramid and every seam mask a Gaussian pyramid, and each band is blended with its own blurred mask. Coarse bands (sky, exposure) therefore change over a wide zone and fine detail over a narrow one, so seams disappear without ghosting. Pixels outside a photo are filled by normalised blur first, so no black seeps in.
11. **Auto-crop** to the largest axis-aligned rectangle of valid pixels (histogram-stack algorithm).

![layout](docs/layout.jpg)
*`--debug` layout: where each photo landed, numbered in the detected order.*

![blending](docs/blending_comparison.jpg)
*The seam with the biggest exposure jump. `none` shows the hard cut; feather and multi-band hide it; gain compensation also removes the brightness step.*

## Results

`tools/make_views.py` paints a wide synthetic skyline (pyramids, minarets and domes, Cairo blocks with windows, palms, road signs, sand) on a cylinder. A virtual phone (62° field of view) then turns about its vertical axis with hand-held pitch/roll jitter. Every shot gets its own exposure gain, vignetting, noise and JPEG compression, and file names are shuffled. Half the sets also contain an **unrelated photo** of a different skyline that shares the same road-sign font (a deliberately nasty distractor). The true yaw of every shot is known.

**10 held-out sets** (2–6 photos, 30–50% overlap, seeds never used while developing) — `docs/eval_holdout.txt`:

| | SIFT | ORB |
|---|---|---|
| Exact left-to-right order recovered | **9 / 10** | 7 / 10 |
| Unrelated photo rejected | **5 / 5** | 5 / 5 |
| Focal length error (median) | **0.6%** | 3.9% |
| Rotation between neighbours, mean error | **0.64°** | 1.98° |
| Alignment RMS of all inlier matches | **0.72 px** | 1.17 px |
| Time per set (2 CPU cores) | 2.7 s | 3.2 s |

The SIFT failure is a 4-photo set where one neighbouring pair overlaps mostly in sky and sand. The link between the two halves fails the trust test, so the larger half is stitched and the other two photos are reported as discarded rather than guessed. ORB's binary descriptors are faster to match, but they are less distinctive on the flat, painted textures, and that shows in every column. This is a good comparison for the report.

**Re-check on 10 more fresh sets** (same mix of sizes and overlaps, seeds 7101–7110, generated after the code was final):

| | SIFT | ORB |
|---|---|---|
| Exact left-to-right order recovered | **9 / 10** | 8 / 10 |
| Unrelated photo rejected | **5 / 5** | 5 / 5 |
| Focal length error (median) | 1.4% | 1.5% |
| Alignment RMS of all inlier matches | **0.71 px** | 1.15 px |

The order and distractor results hold. Two sets were harder than anything in the first ten:
- **seed 7104:** the leftmost shot was discarded, the same failure mode as above. The other three were stitched in the right order.
- **seed 7106:** 5 shots with only 30% overlap, spanning 173°. The order was right, but the focal length was estimated 17% short, so that panorama comes out a little squeezed sideways. Low overlap over a very wide sweep is the weak case for estimating the focal length from homographies. More overlap (≥ 40%) avoids it.

This re-check also found and fixed a bug in `--debug`. It re-detected the features to draw the match figures, but the pipeline detects on a cylinder-warped copy, so the match indices pointed at the wrong keypoints. The figures showed criss-crossing "inlier" lines, and on seed 7104 the run crashed. The figures now use the keypoints the registration actually used (`docs/matches_example.jpg` was redrawn), and `tests/` has a regression test.

Reproduce:
```bash
python tools/make_views.py --n 5 --overlap 0.4 --seed 61 --distractor --out data/hold01   # ... more sets
python evaluate.py data/hold* --orb
```

## Real photos

Seven hand-held phone shots of the HUB 1 mall, taken from one window and sent over WhatsApp (960×1280, no EXIF). They were given in file-name order, not left to right:

![real panorama](docs/real_hub1_panorama.jpg)

All 7 were linked (every pair shared 328–2246 inlier matches). The order was found automatically, the alignment RMS is **0.97 px** after global refinement, and the run took 14 s. The sweep is narrow, so the plane projection was chosen. The near palm tree and the lamp post show no visible doubling, even at full resolution. Shooting from one spot kept the parallax small.

## Known limitations
- **Parallax.** The model assumes the camera only rotates. If you walk between shots, nearby objects ghost or double. Turn on the spot; foreground objects closer than ~3 m are the usual culprits.
- **Moving people and cars** in the overlaps can ghost. Multi-band picks one photo per pixel near the seam, which helps, but a seam-finding step that avoids people (graph cut) would be the next upgrade.
- **Textureless overlaps** (sky, sand, white walls) may not link. Shoot with more overlap.
- **Only one panorama per run.** When the match graph splits into separate groups, the largest is stitched and the rest are listed as discarded. Stitching every group separately is a small extension.
- **Synthetic numbers.** Pair them with real campus or landmark series in the report. On real photos there is no ground-truth yaw, so report the alignment RMS and show crops of the seams.

## Project layout
```
stitch.py                 CLI + report, --debug figures, --compare-blending
evaluate.py               order / distractor / focal / rotation / RMS metrics vs truth.json
panorama/geometry.py      DLT homography, affine fit, RANSAC, cylinder maps, focal from H
panorama/features.py      SIFT/ORB detection (optionally on a cylinder pre-warp), ratio + cross-check matching
panorama/registration.py  all-pairs verification, max spanning tree, reference, chaining, global refinement
panorama/blend.py         gain compensation, none / feather / multi-band blending
panorama/crop.py          largest valid rectangle
panorama/stitcher.py      the full pipeline, inverse warping, match visualisation
tools/make_views.py       synthetic hand-held photo series with known geometry
tests/                    pytest suite
samples/landmark_set/     5 shuffled views + 1 distractor (+ truth.json) and the resulting panorama
docs/                     figures, example report, held-out results
```
