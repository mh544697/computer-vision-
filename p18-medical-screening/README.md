# Pneumonia Screening on Pediatric Chest X-rays

CSE381 Computer Vision, Project 18 (Tier 3). A transfer-learned CNN that flags chest X-rays with
pneumonia, built the way a screening tool has to be judged:

- **Patient-level splits**, so the same child is never in both training and validation.
- **Every model reported with sensitivity, specificity, precision, AUROC and AUPRC**, at thresholds
  chosen on validation, never on test.
- **Class imbalance handled four ways and compared.**
- **Calibrated probabilities** (temperature scaling).
- **Results split by pneumonia type** (bacterial vs viral: the brief's stretch goal).
- **Occlusion and Grad-CAM maps**, with a measured check that the model looks at the lungs, not the film's border.

*Coursework. Not a medical device.*

| | |
|---|---|
| Data | Kermany et al. 2018: 5 856 pediatric chest X-rays (Guangzhou), NORMAL / PNEUMONIA (bacterial, viral). [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) · [Mendeley](https://data.mendeley.com/datasets/rscbjbr9sj/2) · or MedMNIST's 224 px PneumoniaMNIST |
| Run it | `notebooks/P18_pneumonia_screening_colab.ipynb` on a Colab / Kaggle T4 GPU: ≈ 2.5 h for every experiment, resumable |
| Results | `report.py` writes `docs/RESULTS.md` with all tables and figures from your run |

## Status of the results

The dataset sits on Kaggle and Zenodo, which the environment this was built in cannot reach. So:

- **The code was run end to end only on a synthetic stand-in.** `tools/make_synthetic_cxr.py` draws fake X-rays
  with Kermany-style file names, several images per patient and the same 1:3 imbalance. That checked every step
  (data preparation, every experiment group, analysis, report, prediction) and is the basis of the 9 tests.
- **The synthetic numbers mean nothing medically and are not reported here.**
- **The notebook produces the real results.** Run it on Colab or Kaggle, then copy the tables from your
  `docs/RESULTS.md` into this README and your slides.

## Quick start

```bash
pip install -r requirements.txt
# the real data (Kaggle):  kaggle datasets download -d paultimothymooney/chest-xray-pneumonia --unzip
python tools/prepare_data.py --root chest_xray --out data/cache       # patient-level train/val split
python run_experiments.py --cache data/cache --scale full --out runs --save-checkpoints    # GPU: ~2.5 h
python analysis.py --runs runs --cache data/cache --out docs
python report.py --runs runs --out docs                               # -> docs/RESULTS.md
python predict.py some_xray.jpeg --runs runs --operating-point sens95
```

Try it without the data (≈ 1 min on a CPU):
```bash
python tools/make_synthetic_cxr.py --out data/synthetic --patients 60
python tools/prepare_data.py --root data/synthetic --out data/cache_syn --size 128
CXR_PRETRAINED=0 python run_experiments.py --cache data/cache_syn --scale tiny --out runs_syn --save-checkpoints
python analysis.py --runs runs_syn --cache data/cache_syn --out docs_syn && python report.py --runs runs_syn --out docs_syn --synthetic
```

## Pipeline

1. **Data and splits.** File names carry the patient (`person1_bacteria_1.jpeg`, `IM-0115-0001.jpeg`) and the
   pneumonia type. The official validation folder has only 16 images, so the official train + val sets are
   re-split by patient (85 / 15, per class), and `prepare_data.py` asserts that no patient leaks. The official
   test set (624 images: 234 normal, 390 pneumonia) is untouched. Images are cached as 256 px grayscale and fed
   to the network as 3 channels.
2. **Model.** An ImageNet-pretrained backbone (timm) and a new 2-class head. Frozen (the brief's Week 12
   recipe), partial (the top third of the stages also trains) or full fine-tuning, with the backbone at 1/10 of
   the head's learning rate.
   - Augmentation without flips (a flipped film is another anatomy): crops, ±7° rotation,
     brightness/contrast; "strong" adds translation, shear, blur and erasing.
   - The best epoch is chosen on **validation AUROC**: accuracy would reward saying "pneumonia" to everyone.
3. **Imbalance** (pneumonia ≈ 74 % of training).
   - Cross-entropy, class-weighted cross-entropy, or focal loss (γ = 2), crossed with ordinary shuffling or a
     class-balanced sampler.
   - The operating point is set separately, on validation.
4. **Reporting** (Week 11).
   - Threshold-free: AUROC and AUPRC.
   - At three thresholds chosen on validation: 0.5; Youden's J; and `sens95`, the highest threshold keeping
     validation sensitivity ≥ 95 %. That is a screening choice: a missed pneumonia costs more than a second look.
   - At each: sensitivity, specificity, precision, NPV, F1 and the confusion matrix.
   - Sensitivity by subtype (bacterial / viral).
   - Calibration error before and after temperature scaling.
5. **Interpretability** (Week 12), in `analysis.py` for the best model:
   - Occlusion sensitivity (a grey square slid over the image; the drop in P(pneumonia)) and Grad-CAM, shown for a
     true positive, a false negative, a false positive and a true negative.
   - The share of occlusion evidence that falls in the outer 12 % border, over 40 pneumonia test images. X-ray
     models are known to read markers and positioning instead of lungs (Zech et al. 2018), and this number checks
     for it.

## Experiments (the "creativity" part: what is varied and why)

| group | what changes | what it answers |
|---|---|---|
| `lr_sweep` | 10 learning rates (1 → 3·10⁻⁵) × SGD / Adam / AdamW × 3 seeds, frozen DenseNet-121 + linear head (cached features: seconds per run) | how sensitive transfer learning is to the LR, and which optimizer tolerates a bad choice |
| `backbones` | DenseNet-121 (CheXNet's backbone), ResNet18-D, ResNet-50, EfficientNet-B0, MobileNetV3, ConvNeXt-T; LR picked per backbone on validation | is a bigger or newer ImageNet model better for X-rays; params and CPU latency side by side |
| `lr_finder` | Smith's LR range test | does the cheap test agree with the sweep's best LR |
| `finetune` | frozen / partial / full × 3 LRs | how much of the network to retrain for a domain far from ImageNet |
| `imbalance` | loss {CE, weighted, focal} × sampler {shuffle, balanced} | do imbalance tricks improve ranking (AUROC) or only move the 0.5 threshold? |
| `image_size` | 224 vs 320 px | small opacities vs compute |
| `augmentation` | none / basic / strong | robustness vs underfitting |
| `optimizers`, `schedulers` | SGD / Adam / AdamW; constant / step / cosine / one-cycle | training dynamics at the tuned LR (training curves in the report) |

Questions to answer from your `RESULTS.md` (the evaluation is built so each has a measured answer):

- Does a class-weighted loss raise AUROC, or does it just shift the operating point that choosing the threshold
  on validation already fixes?
- How large is the gap between bacterial and viral sensitivity? Viral pneumonia is subtler on X-rays.
- How much does temperature scaling cut the calibration error?
- Does the evidence sit in the lungs, or on the border?

## Known limitations

- **No real-data results in this repository:** see *Status*. Every number in `docs/RESULTS.md` comes from your run.
- **One hospital, children aged 1–5.** A model trained here will not transfer to adult X-rays or to other
  scanners and hospitals without new validation. Accuracy on this dataset is known to be optimistic for exactly
  that reason.
- **The official test set** has a different class balance (62 % pneumonia) from training (74 %). Precision
  depends on prevalence, so the precision measured here does not carry over to a clinic with a different
  prevalence.
- **MedMNIST** (option B) has no patient ids or subtypes: the stratified table stays empty, and leakage cannot
  be checked.
- **Labels are one reading per image** (two experts, a third for the test set, in the original paper); there is
  no consensus or follow-up ground truth.
- **Occlusion and Grad-CAM show where the evidence is, not why.** A map on the lungs is necessary, not
  sufficient, for trusting a model.

## Reproduce

All splits and runs are seeded. `run_experiments.py --list` shows what has finished; re-running skips it.
`python -m pytest -q tests` runs 9 tests on the synthetic stand-in (≈ 20 s).

## Project layout

```
run_experiments.py   the experiment groups (resumable); --scale full | local | tiny
analysis.py          the best model: ROC/PR with operating points, calibration, occlusion + Grad-CAM, border check
report.py            docs/RESULTS.md + figures from runs/
predict.py           screen X-ray files at a validation-chosen operating point
cxr/
  data.py            file-name parsing (patient, subtype), patient-level split, cache; MedMNIST reader
  engine.py          training (weighted / focal loss, balanced sampler, AUROC-based selection), LR range test
  experiments.py     the groups and how each run is scored
  metrics.py         AUROC, AUPRC, thresholds (0.5 / Youden / sens95), ECE, temperature scaling
  explain.py         occlusion sensitivity, Grad-CAM, border share
  models.py, probe.py  backbones + freezing strategies; cached-feature linear heads
tools/
  prepare_data.py    scan, split by patient, cache
  make_synthetic_cxr.py  the synthetic stand-in (for tests and a dry run only)
notebooks/           the Colab / Kaggle notebook
tests/test_cxr.py    9 tests
```
