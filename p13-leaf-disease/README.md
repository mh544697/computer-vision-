# Egyptian Crop Leaf-Disease Classifier (tomato)

CSE381 Computer Vision, Project 13 (Tier 3). Ten tomato-leaf conditions from phone-style photos.
The pipeline follows the brief:

1. A classical baseline (colour/texture features + kNN).
2. Transfer learning (frozen ImageNet backbone + new head, then partial and full fine-tuning).
3. A comparison of the two, with the accuracy delta.

Around it are about 200 measured runs that vary the learning rate, the optimizer, the model, the schedule,
how much of the network trains, the augmentation and the amount of data. Every model is also tested on real
**field photos**, where the honest story of this dataset is.

![the background alone predicts the disease](docs/shortcut.png)

## Headline

| | PlantVillage test (lab photos) | PlantDoc (field photos) |
|---|---|---|
| Classical: colour + texture of the leaf, kNN | 81.1 % | 12.6 % |
| Classical: colour + texture of the whole image, kNN | 88.4 % | 14.0 % |
| CNN, frozen EfficientNet-B0 + linear head (the Week 12 recipe) | 93.1 % | 24.8 % |
| **CNN, MobileNetV3 fully fine-tuned (best on validation)** | **95.9 %** | **29.6 %** |

**Accuracy delta (brief): +14.8 points** for the CNN over the leaf-feature kNN, +7.5 over whole-image kNN.
Both numbers come from the local CPU runs: 300 images per class, 750 test images. Scale and the notebook are
covered below.

Three findings matter more than the headline:

1. **PlantVillage has a shortcut.** The same kNN on the *background only* (leaf masked out) gets 86.9 %. On
   the four image corners alone it gets 79.9 %; 91 % of images have under 5 % leaf in those corners. Each
   disease was photographed in its own sessions, so lighting, background and camera identify the class.
2. **So the lab accuracy does not reach the field.** Every model, classical or CNN, falls to 12–30 % on PlantDoc
   field photos. There are 8 classes, and always guessing the commonest one would score 20 %. The field confusion matrix shows field leaves pushed into "late
   blight" and "septoria", and "healthy" never predicted.
3. **What helps in the field:**
   - Augmentation: none → basic raises field accuracy 21.3 % → 28.1 %, though the lab test drops 0.8 points.
   - A handful of real field photos: 20 per class raise field accuracy 24.9 % → 41.8 %, and lab accuracy stays
     at 92 %.

   This is the measured case for the brief's "self-captured local leaves".

## Quick start

```bash
pip install -r requirements.txt
# data: PlantVillage + PlantDoc straight from GitHub (tomato folders only, ~650 MB)
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git pv
(cd pv && git sparse-checkout init --no-cone && printf '/raw/color/Tomato___*\n' > .git/info/sparse-checkout && git checkout)
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git plantdoc
(cd plantdoc && git sparse-checkout init --no-cone && printf '/train/Tomato*\n/test/Tomato*\n' > .git/info/sparse-checkout && git checkout)

python tools/prepare_data.py --plantvillage pv/raw/color --plantdoc plantdoc --max-per-class 300 --out data/cache300
python baseline.py --cache data/cache300 --out runs/baseline                       # ~1 min
python run_experiments.py --cache data/cache300 --scale local --out runs --save-checkpoints   # CPU: ~2.5 h; GPU: minutes
python report.py --runs runs --out docs --cache data/cache300                      # -> docs/RESULTS.md + figures
python predict.py samples/photos --checkpoint samples/best_model_local.pt          # try the included model
```

**Full scale on a GPU:** `notebooks/P13_leaf_disease_colab.ipynb` (Colab or Kaggle, T4) runs all of this on all
18 146 images, with 6 backbones and EfficientNet-B0 fine-tuned at 224 px, in ≈ 3 h. It is resumable.
`runs/results.jsonl` here holds every local run (config + metrics) behind the numbers in this README.
`docs/RESULTS.md` is the full auto-generated report.

**Demo (stretch goal):** `app.py` is a Gradio app for Hugging Face Spaces (upload a photo, get the top-3
diagnosis). Deployment steps are in its docstring and the notebook's last cell.

## Pipeline

1. **Data** (`tools/prepare_data.py`):
   - Every source's folder names map to 10 classes (bacterial spot, early blight, late blight, leaf mould,
     septoria, spider mites, target spot, yellow leaf curl, mosaic, healthy).
   - Exact duplicates are dropped (14), then a stratified, seeded 60 / 15 / 25 split.
   - Images go to a 256 px uint8 memory-mapped cache, so no JPEG decoding per epoch.
   - PlantDoc's tomato photos (741; spider mites dropped with 2 photos) are the external field test, never
     trained on except in the few-shot experiment.
2. **Classical baseline** (`leafdx/classical.py`, Week 11):
   - Leaf mask: Otsu on HSV saturation, the largest component, and lesions filled back in.
   - Features: HSV histograms, Lab colour moments, uniform LBP at two radii, GLCM statistics (77 numbers).
   - kNN with k, distance and feature family chosen on validation.
3. **Transfer learning** (`leafdx/models.py`, `engine.py`, `probe.py`, Week 12):
   - Backbones: timm ImageNet backbones with a new dropout + linear head.
   - Strategies: frozen (BatchNorm too), partial (top third of the stages) and full (backbone at 1/10 of the
     head's LR, optional layer-wise decay).
   - Training: AdamW / Adam / SGD, cosine / step / one-cycle / constant schedules with warm-up, gradient
     clipping, mixed precision on GPU; the best epoch is chosen on validation.
   - **Frozen backbone = fixed features**: they are computed once and cached, so LR × optimizer × seed sweeps
     only retrain the head and take seconds.
4. **Evaluation:** accuracy, macro-F1, per-class recall, top-3, calibration error, confusion matrices: on the
   lab test set and on field photos.

## The experiments (what was varied, and what it showed)

All on the local scale: 300 images per class, CPU. Probe runs use frozen 224 px features with 3 seeds;
fine-tuning runs use MobileNetV3 at 160 px, 6 epochs, one seed each.

### 1. Learning rate × optimizer (frozen EfficientNet-B0, 90 runs)

![learning-rate sweep](docs/lr_sweep.png)

| optimizer | best LR | validation at best | validation at 3e-5 | test at best LR |
|---|---|---|---|---|
| SGD + momentum | 0.1 | 90.4 % | 37.0 % | 92.0 % |
| Adam | 0.03 | 90.7 % | 68.5 % | 92.3 % |
| AdamW | 0.1 | 90.9 % | 68.5 % | 91.8 % |

- All three reach the same accuracy, but at different learning rates.
- Too small an LR is far worse than too large: a linear head on good features stays stable up to LR 1.
- SGD is the most LR-sensitive: 37 % at 3e-5 against 68.5 % for Adam.
- Adam and AdamW are identical at LR ≤ 3e-3 and within 1.4 points above it: decoupled weight decay barely matters
  for a 12 810-parameter head.

### 2. Model choice (frozen, LR picked per backbone on validation, 3 seeds)

![backbones](docs/backbones.png)

| backbone | params | CPU ms/image | PlantVillage test | field |
|---|---|---|---|---|
| EfficientNet-B0 | 4.0 M | 24 | 93.1 ± 0.3 % | 24.8 % |
| MobileNetV3-L | 4.2 M | 18 | 92.8 ± 0.1 % | 24.6 % |
| ResNet-50 | 23.5 M | 76 | 90.9 ± 0.1 % | 25.6 % |
| ResNet18-D | 11.2 M | 30 | 86.8 ± 0.3 % | 21.6 % |

The two smallest, newest backbones win: more parameters did not mean better frozen features here. MobileNetV3
is the deployment pick (fastest, 0.3 points behind). The notebook adds ConvNeXt-T and ViT-S at full scale.

### 3. How much of the network to train × learning rate (MobileNetV3, fine-tuned)

![fine-tuning strategies](docs/finetune.png)

| head LR | frozen | partial (top third) | full |
|---|---|---|---|
| 3e-3 | 86.7 % | 94.5 % | **95.1 %** |
| 1e-3 | 81.5 % | 90.7 % | 93.7 % |
| 3e-4 | 71.9 % | 83.1 % | 84.0 % |

- Fine-tuning adds 8 points over the frozen recipe at the same 160 px and 6 epochs. The cached-feature probe at
  224 px, trained for 30 epochs, gets the frozen MobileNetV3 to 92.8 %.
- The **learning rate moves accuracy 11 points, more than the strategy does**.
- Smith's LR range test suggested 5.7e-3 (steepest descent), the right order of magnitude next to the sweep's
  3e-3 (`docs/lr_finder.png`): a cheap first guess, not a replacement for the sweep.

### 4. Schedule, optimizer, regularisation (full fine-tune at LR 3e-3)

![training curves](docs/training_curves.png)

| variant | validation | PlantVillage test | field |
|---|---|---|---|
| cosine (base) | 96.4 % | 95.1 % | 28.1 % |
| constant LR | 96.0 % | 96.0 % | 29.4 % |
| step decay | **96.9 %** | 95.9 % | 29.6 % |
| one-cycle | 96.7 % | 96.9 % | 30.1 % |
| Adam instead of AdamW | 96.7 % | 95.6 % | 27.8 % |
| SGD + momentum (LR 0.03) | 93.1 % | 93.2 % | 26.9 % |
| label smoothing 0.1 | 96.9 % | 96.3 % | 28.3 % |
| layer-wise LR decay 0.75 | 94.4 % | 94.1 % | 26.9 % |

Differences of about 1 point are within one-seed noise (the frozen runs vary ±0.3 points between seeds;
fine-tuning varies more). The clear effects:

- SGD trails the adaptive optimizers by 2–3 points in 6 epochs.
- Layer-wise decay hurts. With the backbone already at 1/10 of the head's LR, it freezes the early layers almost
  completely, and PlantVillage needs them adapted.

### 5. Augmentation: lab vs field

![augmentation](docs/augmentation.png)

No augmentation gives the best lab score and the worst field score. That is exactly what a model that learned
the photo set-up would do.

### 6. Data efficiency and few-shot field adaptation

![data efficiency](docs/data_efficiency.png)

| images per class | 4 | 9 | 18 | 45 | 90 | 180 |
|---|---|---|---|---|---|---|
| CNN features + linear head | 58.0 % | 69.9 % | 78.9 % | 86.0 % | 90.3 % | 93.1 % |
| colour/texture kNN (whole image) | 52.7 % | 61.7 % | 71.5 % | 78.7 % | 84.3 % | 88.4 % |

With 45 labelled photos per class the CNN is within 2.4 points of the classical pipeline trained on 180, and with
90 it beats it.

![few-shot field](docs/few_shot_field.png)

Adding k PlantDoc photos per class to the PlantVillage training set: 0 → 24.9 %, 1 → 30.8 %, 5 → 35.0 %,
20 → **41.8 %** on the remaining field photos (5 random draws each), with PlantVillage accuracy unchanged.

![confusion matrices](docs/confusion.png)

## Known limitations

- **Lab accuracy overstates real-world accuracy.** The shortcut test and the PlantDoc numbers above are the
  evidence. Do not present 95.9 % as field performance. A useful field model needs field photos in training
  (the few-shot curve has not levelled off at 20 per class).
- **Local runs are reduced-scale:** 300 images per class (of up to 5 357), MobileNetV3 at 160 px, 6 epochs,
  one seed per fine-tuning run. Small differences between fine-tuning variants (about 1 point) are not
  significant. The notebook repeats everything at full scale.
- **PlantDoc is a hard, partly mismatched test:** bounding-box-level images of whole plants and several leaves,
  labelled by people from web images, without spider mites or target spot.
- **The classical leaf mask misses shaded leaf halves** (low saturation), which costs the leaf-only kNN some
  accuracy.
- **Field robustness was measured on PlantDoc only.** No Egyptian field photos were available here; the brief's
  "self-captured local leaves" are still to be added (`prepare_data.py --own`).

## Reproduce

Everything is seeded (splits, initialisation, augmentation order, few-shot draws).

- `run_experiments.py` appends one JSON line per run and skips finished ones, so an interrupted run resumes.
  `--list` shows progress.
- The local runs used the ImageNet weights from timm's GitHub releases, converted to safetensors
  (`--weights-dir`). On Colab, timm downloads the identical weights from the Hugging Face hub automatically.
- `python -m pytest -q tests`: 13 tests on a drawn toy dataset with random weights; about 1 minute on a quiet CPU.

## Project layout

```
baseline.py            classical baseline + the shortcut test (leaf / background / corners / whole image)
run_experiments.py     the experiment groups (resumable; --scale local | full | tiny)
report.py              docs/RESULTS.md and all figures from runs/
predict.py             diagnose photos (top-3); --export the best model
app.py                 Gradio demo for Hugging Face Spaces
leafdx/
  data.py              class-name mapping for PlantVillage / PlantDoc / your folders, de-duplication, split, cache
  classical.py         leaf mask, colour/texture features, kNN
  models.py            backbones, frozen / partial / full, discriminative and layer-wise LR
  engine.py            training loop, schedules, augmentation, LR range test
  probe.py             cached features + linear-head training (the fast sweeps)
  experiments.py       the experiment plan and the runner
  metrics.py           accuracy, macro-F1, per-class recall, confusion, top-3, ECE
tools/prepare_data.py  scan, de-duplicate, split, cache
notebooks/             the full-scale Colab / Kaggle notebook
runs/results.jsonl     every local run (config + metrics); runs/baseline/baseline.json
docs/                  RESULTS.md + figures
samples/               best_model_local.pt (MobileNetV3, local run) and test photos (PlantVillage test split, PlantDoc)
tests/test_leafdx.py   13 tests
```

Data credits: PlantVillage (Hughes & Salathé 2015, CC0) and PlantDoc (Singh et al. 2020, CC BY 4.0); the sample
photos come from their test sets.
