# Arabic OCR: Handwritten Letter Classifier and Word Reader

CSE381 Computer Vision, Project 14 (Tier 3). The pipeline follows the brief:

1. Classical preprocessing: binarisation, connected-component segmentation, glyph normalisation.
2. A transfer-learned CNN that classifies the 28 Arabic letters.
3. The stretch goal: a word reader with **word-level accuracy**.

The "creativity" part is 28 measured training runs. They vary the learning rate, the model, pretraining,
input size, augmentation, preprocessing, optimizer, schedule and the backbone's share of the learning rate,
and train on adult vs children's handwriting.

| | AHCD test (adult writers not seen in training) | Hijja test (children 7–12) |
|---|---|---|
| Classical: HOG + kNN | 84.5 % | 29.5 % |
| Classical: HOG + linear SVM | 85.7 % | 30.5 % |
| Small CNN trained from scratch (0.29 M parameters) | 93.1 % | 46.0 % |
| MobileNetV3, ImageNet-pretrained, fine-tuned, 64 px | 95.8 % | 48.5 % |
| **MobileNetV3, ImageNet-pretrained, fine-tuned, 96 px (best on validation)** | **96.5 %** | **52.3 %** |
| MobileNetV3 fine-tuned on AHCD **+ Hijja** | 95.8 % | **85.8 %** |

**Word reader** (letters written separately, 500 words from AHCD test letters): 96.8 % of words segmented
correctly, 95.1 % of letters right, **82.2 % of words fully right, 95.4 % with the lexicon**.

All numbers come from local CPU runs: 200 training letters per class from each dataset (5 600 per dataset),
4 epochs per run; the official AHCD test set (3 360) and the full Hijja test set (9 159). The Colab notebook
reruns everything at full scale.

## Quick start

```bash
pip install -r requirements.txt
python read_word.py samples/word_*.jpg --checkpoint samples/best_model_local.pt    # read the sample words
```
```
word_kitab.jpg: 4 letters (right to left: kaf 100%, teh 96%, alef 100%, beh 100%)
   raw reading: كتاب    closest lexicon word: كتاب
```

The whole pipeline:

```bash
git clone --depth 1 https://github.com/mloey/Arabic-Handwritten-Characters-Dataset.git ahcd
git clone --depth 1 https://github.com/israksu/Hijja2.git hijja
python tools/prepare_data.py --ahcd ahcd --hijja hijja --ahcd-per-class 200 --hijja-per-class 200 --out data/cache_local
python baseline.py --cache data/cache_local --out runs/baseline                              # HOG + kNN / SVM, ~6 min
python run_experiments.py --cache data/cache_local --scale local --out runs --save-checkpoints     # CPU ~1.5 h
python evaluate_words.py --runs runs --cache data/cache_local --out docs                     # word reader
python report.py --runs runs --out docs                                                      # -> docs/RESULTS.md
```

**Full scale on a GPU:** `notebooks/P14_arabic_ocr_colab.ipynb` uses all 13 440 + 37 933 training letters,
12 epochs and the same experiment groups (≈ 1.5–2 h on a T4, resumable). It also has a cell for reading a photo
of your own handwriting.

## Pipeline

1. **Data** (`arocr/data.py`). Both datasets use one 28-letter label set.
   - AHCD's CSV images are stored transposed and are turned back.
   - Hijja's 29th class (hamza) is not in AHCD and is dropped.
   - Ink is white on black. 10 % of each official training set is held out for validation; the official test
     sets are untouched.
   - AHCD's train and test writers are disjoint, so its test accuracy is accuracy on new writers.
2. **Classical preprocessing (Week 14).** Normalisation: Otsu binarisation → crop to the bounding box of *all*
   the ink (the dots too) → centre on a square with a margin → resize. Children's glyphs in Hijja are small and
   off-centre, and this step alone adds 5 points on them (below).
3. **Classifier (Week 12).**
   - Models: an ImageNet-pretrained timm backbone with a new head, or a 5-layer CNN from scratch; grayscale is
     repeated to 3 channels.
   - Augmentation without flips (a mirrored letter is another letter, or none): small rotation, shift, scale
     and shear. "Strong" adds elastic distortion, stroke-thickness changes and erasing.
   - Training: AdamW with a cosine schedule; the backbone at a fraction of the head's LR; best epoch chosen on
     validation.
4. **Word reader** (`arocr/words.py`, `read_word.py`).
   - Photos with dark ink on light paper are detected and inverted, with an adaptive threshold for uneven light.
   - Connected components → specks removed relative to the *median* stroke size (an absolute image-area
     threshold deleted the dots: the tests caught it) → components that overlap horizontally merge, so dots join
     their letter → letters sorted right to left → each one normalised and classified.
   - Decoding: raw (each letter's top class) or **lexicon**: the dictionary word of the right length with the
     highest summed log-probability (73 everyday words).

## The experiments (what was varied, and what it showed)

### Learning rate: the first grid was too narrow

![learning-rate sweep](docs/lr_sweep.png)

| head LR | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---|---|---|---|---|---|---|
| MobileNetV3 (pretrained), validation | 31.5 % | 63.1 % | 85.7 % | 93.3 % | 95.3 % | **96.3 %** | 94.3 % |
| small CNN (scratch), validation | – | 71.8 % | 89.6 % | **94.2 %** | 93.3 % | – | – |

- The first sweep stopped at 1e-2, and that was its best point: an optimum at the edge of a grid is not an
  optimum. Extending it found 3e-2 one point better on validation (+2.4 on children), and 1e-1 worse, so 3e-2 is
  the real peak.
- The other groups had already run at 1e-2, the best of the original grid. Their comparisons are all at the
  same LR, so they stay valid relative to each other. The notebook's grid starts wide (1e-1 … 1e-4).
- At these 4 epochs, each step below the optimum costs more: 3× too small −1 point, 10× −3, 30× −11,
  300× −65. LR is the single most important setting here.
- The small CNN peaks at a lower LR than the pretrained net. It has no BatchNorm statistics from ImageNet to
  protect, and no head/backbone split.

### Backbone LR as a share of the head's (head LR 3e-2)

| backbone LR multiplier | × 0.1 | × 0.3 | × 1.0 |
|---|---|---|---|
| validation | **96.3 %** | 95.8 % | 94.0 % |
| Hijja test | 50.9 % | 46.6 % | 44.9 % |

The new head needs a high LR, but the pretrained layers do best at about 3e-3. Discriminative learning rates
pay off even on a domain this far from ImageNet.

### Models: what pretraining is worth

| model | parameters | AHCD test | Hijja test |
|---|---|---|---|
| MobileNetV3, **random init**, fine-tuned | 4.2 M | 86.6 % | 33.2 % |
| MobileNetV3, pretrained, **frozen** (only the head learns) | 4.2 M (0.04 M trained) | 82.1 % | 30.7 % |
| small CNN from scratch | 0.29 M | 93.1 % | 46.0 % |
| MobileNetV3, pretrained, fine-tuned | 4.2 M | 95.8 % | 48.5 % |
| EfficientNet-B0, pretrained, fine-tuned | 4.0 M | 96.2 % | 48.5 % |
| ResNet18-D, pretrained, fine-tuned | 11.2 M | 96.3 % | 48.3 % |

- **The same architecture gains 9.2 points from ImageNet pretraining** (86.6 → 95.8 %), even though letters
  look nothing like ImageNet: the pretrained filters (edges, strokes, curves) transfer.
- The **frozen** recipe is the weakest (82.1 %): ImageNet's last-layer features do not describe Arabic letters,
  so the backbone must adapt. This is the opposite of the plant-disease project, where frozen features were
  strong.
- A small CNN from scratch comes within 2.7 points with 14× fewer parameters. With 5 600 training letters, a
  small model is a reasonable choice; the gap may widen at full scale.

### Input size, augmentation, preprocessing, optimizer, schedule (head LR 1e-2)

| variant | validation | AHCD test | Hijja test |
|---|---|---|---|
| **64 px, affine augmentation, normalised glyphs, AdamW, cosine (base)** | 95.3 % | 95.8 % | 48.5 % |
| 32 px (native resolution) | 88.1 % | 88.6 % | 35.7 % |
| 96 px | **96.6 %** | **96.5 %** | **52.3 %** |
| no augmentation | 95.6 % | 94.9 % | 45.9 % |
| strong augmentation (+ elastic, thickness, erasing) | 95.0 % | 94.4 % | 47.7 % |
| raw glyphs (not cropped and centred) | 95.5 % | 95.2 % | 43.5 % |
| SGD + momentum (LR 0.1) | 93.2 % | 93.3 % | 44.7 % |
| Adam | 95.0 % | 93.4 % | 50.4 % |
| constant LR | 92.5 % | 92.5 % | 46.1 % |
| one-cycle | 96.1 % | 95.3 % | 47.2 % |

What changes the result:

- **Upsampling** the 32 px glyphs: +7 points at 64 px. The pretrained network's receptive fields expect bigger
  objects.
- **The LR schedule:** constant LR is 3 points behind any decaying schedule.
- **Normalisation:** it matters little for adults, whose letters are written in boxes, but adds **5 points on
  children's** writing.

Augmentation changes AHCD accuracy by at most about 1 point. SGD and Adam trail AdamW by 2–2.5 points on AHCD.
That is one seed each, so treat it as indicative; Adam does best on the children's set (50.4 %).

### Adults → children

![cross dataset](docs/cross_dataset.png)

A model trained on adults reads children's letters at 48.5 %. Trained on the children's set it reaches 82.5 % on
children and still 85.7 % on adults. Trained on both, it keeps 95.8 % on adults and reaches **85.8 %** on
children.

Children's handwriting teaches adult handwriting better than the reverse. Hijja also contains every positional
form of each letter (initial, medial, final), which AHCD lacks. For a reader meant for schools, the training set
must include children.

### Which letters get confused

Of the best model's 117 errors on AHCD test, **42 % are between letters with the same body and different dots**:
ث→ت 11 times, ظ→ط, ق→ف, ض→ص and خ→ح 4–5 times each. Dots are a few pixels at 32 px. This is where more
resolution helped (96 px was best), and where a next model should spend capacity: a higher-resolution input, or
a separate dot counter.

### Word reader

![segmented sample words](docs/words.png)

| letter spacing | segmented correctly | letters, true boxes | letters, own segmentation | words, raw | words, lexicon |
|---|---|---|---|---|---|
| normal (4–12 px gaps) | 96.8 % | 94.6 % | 95.1 % | 82.2 % | **95.4 %** |
| tight (letters touch) | 70.8 % | 92.0 % | 93.5 % | 58.0 % | 70.0 % |

- A 3–4-letter word is fully right only if every letter is: 95 % per letter gives about 82 % per word.
- The lexicon recovers most of that, because a single wrong letter rarely makes another dictionary word.
- With touching letters, connected components merge neighbours, and segmentation becomes the bottleneck (70.8 %).

## Known limitations

- **Separate letters only.** Real Arabic handwriting is cursive: most letters join their neighbours and change
  shape with position. Connected-component segmentation cannot split joined letters (the "tight" row shows the
  failure). Cursive words need a sequence model (CRNN + CTC) trained on word images, outside this project.
- **Synthetic words:** the word test assembles real AHCD test letters into words. Spacing, size and baseline
  jitter are simulated, not photographed. `read_word.py` works on photos (the samples go through the photo
  path), but no real photographed words were measured here.
- **Local runs are reduced:** 200 letters per class per dataset, 4 epochs, one seed. Most runs peaked at their
  last epoch, so they were still improving: absolute numbers will rise at full scale, and sub-point
  differences are noise.
- **Hamza and the letter forms** (taa marbuta, alef maqsura, hamza on a seat) are outside the 28 classes; the
  lexicon avoids them.
- **Hijja's official split** may share writers between train and test (the dataset does not document it), so
  the Hijja-trained numbers may be optimistic. AHCD's split is writer-disjoint.

## Reproduce

Everything is seeded.

- `run_experiments.py` records one JSON line per run (`runs/results.jsonl`, shipped) and skips finished runs;
  `--list` shows progress.
- The local runs used the ImageNet weights from timm's GitHub releases, converted to safetensors
  (`--weights-dir`); on Colab timm downloads the same weights from the Hugging Face hub.
- `python -m pytest -q tests`: 10 tests, offline.
  - Fake AHCD/Hijja files in the real formats (transposition, header, hamza).
  - Glyph normalisation; dots kept with their letters; photo inversion.
  - Lexicon decoding.
  - An end-to-end runner → report → word evaluation on drawn glyphs.

## Project layout

```
baseline.py            HOG + kNN / linear SVM
run_experiments.py     the experiment groups (resumable; --scale local | full | tiny)
evaluate_words.py      word-level accuracy (segmentation, letters with true / own boxes, raw, lexicon)
read_word.py           read a photographed word, draw the letter boxes
report.py              docs/RESULTS.md + figures (incl. the "same body, different dots" error analysis)
arocr/
  data.py              AHCD + Hijja loaders, one label set, glyph normalisation, splits
  words.py             lexicon, word synthesis, segmentation with dot grouping, decoding
  models.py            small CNN, pretrained and random-init timm backbones, freezing, discriminative LR
  engine.py            training, glyph augmentation (affine, elastic, stroke thickness), LR range test
  experiments.py       the experiment plan and runner
  metrics.py           accuracy, macro-F1, per-letter recall, confusion
tools/prepare_data.py  load, hold out validation, cache raw + normalised glyphs
notebooks/             full-scale Colab / Kaggle notebook
runs/                  results.jsonl (every run), baseline/baseline.json, words.json
docs/                  RESULTS.md + figures
samples/               best_model_local.pt (MobileNetV3, 96 px) and three photo-style word images
tests/test_arocr.py    10 tests
```

Data credits: AHCD (El-Sawy, Loey & El-Bakry 2017) and Hijja (Altwaijry & Al-Turaiki 2020), both from the
authors' GitHub repositories.
