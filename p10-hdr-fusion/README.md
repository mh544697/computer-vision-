# Multi-Exposure HDR Fusion for Harsh Desert Lighting

Blinding sun and deep shade in one frame: merge a 3–5 shot exposure bracket into one high-dynamic-range radiance map, then tone-map it to an 8-bit image that keeps both the sky and the doorways.

CSE381 Computer Vision, Tier 2 project 10.

![bracket to HDR](docs/bracket_to_hdr.jpg)

*Top row: a hand-held 3-shot bracket (−2/0/+2 EV) in which a person walks between shots. Middle row: the merge without deghosting shows the person three times. With deghosting there is one person. The last image is the true scene with the same tone mapping. Bottom row: global tone mapping, exposure fusion (for comparison), and the pixels rejected as moving.*

**Result.** On synthetic scenes with known radiance (11–12 stops):
- With 3 shots the merge is within **0.015 stops in mid-tones and 0.09 stops in deep shade**, and 98% of pixels are within a third of a stop. With 5 shots, shade error drops to 0.05 stops.
- Deghosting cuts badly wrong pixels where someone moved from **57% to 7%**.
- The pipeline also runs on a real 16-shot bracket (see Results).

| Brief asks for | Where |
|---|---|
| Capture a 3–5 exposure bracket | `hdr/io.py` reads times from `--times`, OpenCV's `list.txt`, a sidecar JSON or EXIF. `tools/make_scene.py` synthesises brackets with ground truth. |
| Linearise (undo gamma) | `hdr/response.py` has three curves: assumed gamma; Debevec–Malik recovery; and a robust parametric fit from exposure ratios. The CLI picks whichever makes the shots agree best (no ground truth needed). |
| Weighted merge | `hdr/merge.py`: per-pixel weighted average of ln radiance, using hat or SNR weights, with fallbacks for pixels clipped in every shot |
| Tone-map to 8-bit | `hdr/tonemap.py`: Reinhard (global), Durand–Dorsey (local, bilateral base/detail), plus Mertens exposure fusion as a baseline |
| Stretch: ghost removal | Reference-based deghosting: pixels that disagree with the middle shot (or with the next shot toward it) are dropped, with feathered masks |
| Extra | Hand-held alignment (MTB, from scratch, with a fix for extreme exposures), evaluation against the true radiance with ablations, and a real-bracket check |

## Quick start

```bash
pip install -r requirements.txt

python hdr_merge.py samples/street/street_0.jpg samples/street/street_1.jpg samples/street/street_2.jpg -o out/street
python hdr_merge.py samples/street_ghost --deghost -o out/ghost          # a folder: times from its sidecar JSON
python hdr_merge.py my_bracket/*.jpg -o out/mine                         # times from EXIF
python hdr_merge.py a.jpg b.jpg c.jpg --times 0.001 0.004 0.016 -o out/x # or give them

python tools/get_memorial.py data/memorial && python hdr_merge.py data/memorial -o out/memorial   # real 16-shot bracket
python -m pytest -q tests
```

Outputs:
- `radiance.hdr`: linear, Radiance RGBE; opens in GIMP, Photoshop, Luminance HDR and Blender
- `durand.jpg` (local), `reinhard.jpg` (global) and `fusion.jpg`
- `response.png`: the response curve used
- `ghosts.jpg`: with `--deghost`
- `report.json`: shifts, the chosen response and its consistency, dynamic range, and clipped pixels before and after

Results for the samples are in `samples/output_*`.

**Shooting a bracket:** use the phone's AE-bracketing or a manual app, 2 EV apart, 3 or 5 shots. Hand-held is fine for shifts up to ±60 px, but rotation is not corrected. Fix the white balance and the focus.

## How it works

1. **Alignment** (`hdr/align.py`), using Median Threshold Bitmaps (Ward 2003).
   - Different exposures can't be compared pixel by pixel, but *which pixels are brighter than the median* is nearly the same at every exposure.
   - Bitmaps are compared by XOR over a 6-level pyramid, so shifts up to ±63 px are found. Pixels near the threshold (noise) are ignored.
   - Two fixes were needed:
     - **Chain each frame to its neighbour** rather than to the far-off middle frame. On the real bracket, the 1/1024 s frame is almost black, its bitmap is noise, and it "matched" 60 px away on a tripod shot.
     - **Threshold both frames at a shared percentile** that is mid-grey in both, instead of the median. In a frame shot 4 stops over, the median pixel is clipped white. Ranks survive any monotone camera response, so the same percentile still picks the same scene points. This raised correct 5-shot alignments from 56/75 to 72/75.
   - A shift is kept only if it clearly beats no shift.
2. **Linearisation** (`hdr/response.py`). The merge needs g = ln f⁻¹: ln(exposure) for every pixel value.
   - *Assumed gamma*: g = 2.2 · ln(Z/255). This is what "undo gamma" usually means.
   - *Debevec–Malik*: solve for 256 values of g and the radiance of 400 sample pixels at once, with a smoothness term.
   - *Parametric* (Mitsunaga–Nayar-style, in log space): g = γ·ln u + a₁(u − 1) + a₂(u² − 1) + a₃(u³ − 1). Every pixel seen well in two shots gives one linear equation, g(Z_j) − g(Z_k) = ln(t_j / t_k). Thousands of them are solved with robust re-weighting, so moving or misaligned pixels don't bend the curve.
   - *Auto* (the default) scores each curve by how well adjacent shots then agree on the radiance of pixels they both see, and picks the best. This needs no ground truth.
3. **Merge** (`hdr/merge.py`). ln E = Σ w(Z_j)(g(Z_j) − ln t_j) / Σ w(Z_j), per channel.
   - The hat weight trusts mid-tones. The SNR weight multiplies it by t_j: of two good readings, the longer exposure collected more light.
   - Pixels clipped in every shot take the shortest shot, and pixels black in every shot take the longest. This is done per channel, which removes a coloured ring around the sun.
4. **Deghosting.**
   - Reference = the middle shot. Each other shot is compared with the reference where both see a pixel well (12–243). Where the reference is clipped or black, it is compared with the next shot toward the reference instead.
   - Pixels more than 0.6 ln units apart get weight 0. The masks are opened, dilated and feathered.
5. **Tone mapping** (`hdr/tonemap.py`).
   - *Reinhard*: scale to a key of 0.18 by the log-average luminance, then L(1 + L/L_white²)/(1 + L).
   - *Durand–Dorsey*: log-luminance = bilateral base + detail. Only the base is compressed to a 5:1 contrast, so texture in both shade and sky survives.
   - Colour is kept by luminance ratios (saturation 0.7), then sRGB encoding.

## Results

`tools/make_scene.py` renders desert streets as linear radiance maps:
- **Scene content:** sun disc and glow, sky, sunlit walls with brick and windows, walls in shade, doorways about 7 stops darker with tiles and a sign inside, and an arcade in sky-lit shade.
- **Camera:** each scene is "shot" with a hidden response curve (gamma 1.8–2.6 with a random toe and shoulder), plus shot and read noise, 8-bit clipping and JPEG 88–96.
- **Bracket:** hand-held, up to ±6 px between shots, with an optional walking person.
- **Truth:** the true radiance, response curve, shifts and moving region are all known.

Radiance error is |log₂(estimate/truth)| in stops, after one global scale, since a merge knows radiance only up to a constant. It is reported by brightness band of the true scene. The sun disc, clipped in every shot, is excluded.

| 3 shots, hand-held (20 scenes) | Shade (darkest 10%) | Mid-tones | Highlights | Within ⅓ stop | Response error |
|---|---|---|---|---|---|
| **Full** (parametric, SNR weights; = auto) | **0.086** | **0.015** | **0.013** | **97.9%** | 0.020 |
| Hat weights | 0.128 | 0.017 | 0.015 | 97.0% | 0.020 |
| Debevec–Malik response | 0.104 | 0.019 | 0.030 | 97.9% | 0.044 |
| Assumed gamma 2.2 | 0.402 | 0.022 | 0.031 | 88.3% | 0.147 |
| No alignment | 0.241 | 0.018 | 0.025 | 91.9% | 0.023 |

| 5 shots, −4…+4 EV (15 scenes) | Shade | Mid | Highlights | Within ⅓ stop |
|---|---|---|---|---|
| **Full** | **0.048** | **0.014** | **0.013** | **97.5%** |
| Debevec–Malik | 0.080 | 0.020 | 0.025 | 97.4% |
| Assumed gamma 2.2 | 0.205 | 0.016 | 0.020 | 95.2% |
| No alignment | 0.225 | 0.017 | 0.022 | 90.6% |

| 3 shots, a person walks between shots (20 scenes) | Shade | Mid | Within ⅓ stop | **Moving region: wrong by > ½ stop** |
|---|---|---|---|---|
| Full, no deghosting | 0.084 | 0.015 | 97.1% | 56.8% |
| Hat weights, no deghosting | 0.124 | 0.017 | 95.8% | 71.6% |
| Debevec–Malik, no deghosting | 0.525 | 0.093 | 84.6% | 62.2% |
| **Full + deghosting** | **0.083** | **0.015** | **98.1%** | **7.2%** |

**Alignment** put 60/60, 72/75 and 58/60 shots within 1 px of the true hand-held shift. **Display:**
- Tone-mapping the merged radiance gives SSIM **0.96–0.98** (Reinhard) and **0.93–0.95** (Durand) against the same operator applied to the *true* scene.
- Clipped (pure black or white) pixels: 2.6–3.1% for the middle shot alone, 0.8–0.9% after Reinhard, 1.1–3.7% after Durand (mostly the sun), and 1.6–2.1% for exposure fusion.

What the tables show:
- **Linearisation matters most in the shade.** Assuming gamma 2.2 gets mid-tones nearly right, because the error is relative to the middle exposure. Deep shade, seen only in the long shot at low pixel values, is off by 0.2–0.4 stops on average. This is the region an HDR is taken for.
- **Debevec–Malik is fine on a clean bracket** but has no protection against outliers. A moving person corrupts its sample pixels, and the curve bends: 0.14 response error and half a stop in the shade. The parametric fit uses exposure *ratios* with robust re-weighting and doesn't care.
- **SNR weights beat the hat function**, by a third in the shade and with fewer ghost pixels. Longer exposures are less noisy.
- **Without alignment**, the ±6 px hand-held shake costs more than any other choice: edges smear and the shade error triples.
- **5 shots halve the shade error** compared with 3: the long shots see the doorways at higher pixel values.

**Real bracket.** Debevec's Memorial Church: 16 shots from 1/1024 s to 32 s, tripod, film scans.
- Alignment correctly finds no shift in all 16 frames.
- Auto picks Debevec–Malik (consistency 0.33, against 0.65–0.67 for the parametric fits). With 16 shots, the non-parametric curve is well constrained, and the cubic parametric model overfits a wiggle.
- Measured dynamic range is 27,000:1 (14.7 stops, from the 0.1st to the 99.9th percentile).
- No ground truth exists, so this demonstrates that the tool runs on real data, not its accuracy. Run `tools/get_memorial.py` to reproduce; the images are not redistributed here.

![response curves](docs/response.png)

## Known limitations
- **Synthetic accuracy numbers.** Real cameras add vignetting, demosaicing, lens flare around the sun, and phone processing that is *not* a fixed curve: tone mapping that changes from shot to shot, and denoising. For real phone brackets, shoot RAW, or at least turn off "HDR" or "smart" processing, so that each JPEG has the same response.
- **Translation only.** Hand-held rotation of more than about 0.3° is not corrected. A homography from feature matches would fix it.
- **Deghosting needs a good reference.** A person who moves *within* the middle shot's clipped sky or black shade cannot be checked against it. Deghosting keeps them from the reference shot, which may be clipped there. Fast motion that is blurred inside one shot is not handled.
- **Tone mapping is taste.** Durand keeps more shade and sky detail but looks flatter, and Reinhard looks more natural but keeps doorways dark. SSIM against "the same operator on the truth" measures the HDR pipeline, not which look is better. Exposure fusion is a different look altogether, so its SSIM against Durand(truth) is not a quality score.

## Reproduce
```bash
python tools/make_scene.py --n 20 --seed 21 --out data/test3
python tools/make_scene.py --n 15 --seed 22 --stops 5 --out data/test5
python tools/make_scene.py --n 20 --seed 23 --motion --out data/ghost
python evaluate.py data/test3 data/test5 data/ghost
python tools/get_memorial.py data/memorial
python tools/figures.py --scene data/ghost/scene_003 --memorial data/memorial --out docs
```
Full output: `docs/eval.txt`.

## Project layout
```
hdr_merge.py           bracket -> radiance.hdr, tone-mapped JPEGs, response plot, ghost map, report
evaluate.py            radiance error by brightness band, response error, alignment, ghosts, display SSIM
hdr/io.py              bracket + exposure times (CLI, list.txt, sidecar JSON, EXIF), .hdr writer
hdr/align.py           MTB alignment: pyramid, neighbour chaining, shared-percentile thresholds
hdr/response.py        gamma / Debevec-Malik / robust parametric response + consistency-based choice
hdr/merge.py           weighted merge (hat / SNR), clipped-pixel fallbacks, reference-based deghosting
hdr/tonemap.py         Reinhard, Durand-Dorsey, Mertens fusion
tools/make_scene.py    synthetic desert scenes, camera response, noise, hand-held brackets, moving person
tools/get_memorial.py  download the real 16-shot Memorial Church bracket (OpenCV test data)
tools/figures.py       README figures
samples/               two 3-shot brackets (one with motion) + outputs
```
