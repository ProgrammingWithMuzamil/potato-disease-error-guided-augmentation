# Enhanced Potato Disease Detection via Transformer-Based Data Augmentation for Precision Agriculture

Error-guided data augmentation for a Vision Transformer (ViT-B/16) that classifies potato leaves as **healthy**, **early blight** or **late blight**. The model is trained on laboratory images (PlantVillage) and tested on 58,707 real field images from Tanzania.

**Author:** Muhammad Muzamil, University Institute of Information Technology, PMAS-Arid Agriculture University Rawalpindi

## Summary

Models trained on clean laboratory photos often lose accuracy on field photos. This project tests whether augmentation guided by the model's own errors closes that gap better than standard augmentation.

- All 21 ViT models (7 strategies × 3 seeds) scored 100% on the 316-image laboratory test set, so the laboratory test could not rank the strategies.
- On field images, **inverse-frequency augmentation was the most stable: 92.71 ± 2.24% macro-F1**.
- The proposed error-guided method scored 94.46% and 96.16% in two seeds but 74.68% in seed 2026. It beat the baseline in 2 of 3 seeds; **consistent superiority was not established**.

![Field macro-F1 by strategy and seed](figures/field_macro_f1_by_seed.png)

## Method

1. **Leaf-level split.** 2,152 unique PlantVillage potato images are split by leaf ID into four fixed sets (table below), so no leaf appears in two sets.
2. **Baseline.** torchvision ViT-B/16 (ImageNet weights), all parameters trained with AdamW (lr 2e-5, weight decay 0.05, batch 8, up to 12 epochs, patience 3). The checkpoint with the best selection macro-F1 is kept.
3. **Error analysis.** The baseline predicts the 324 feedback images. Each class gets a score of `0.5 × (missed / support + largest single confusion / support)`, and its *confusion partner* is the class it is most often mistaken for.
4. **Budget allocation.** A fixed budget of 384 augmented images (`min(training images, 4 × smallest class)`) is shared between at most two positive-score classes in proportion to their scores (largest-remainder rounding).
5. **Hard-sample selection.** For a targeted class, each training image gets a *pair margin*: `logit(true class) − logit(confusion partner)`. The lowest-margin 25% of that class form the source pool (at most 4 variants per source).
6. **Augmentation and refinement.** Variants use horizontal flip (p = 0.5), rotation ±10°, brightness and contrast 0.92–1.08. The baseline is refined (last two encoder blocks, final norm and head; AdamW, lr 1e-5, up to 5 epochs, patience 2) on 1,680 rows per epoch.
7. **Evaluation.** All models are frozen (SHA-256 hashes) before the laboratory test and the field evaluation. No tuning uses test or field results.

### Strategies compared (same 384-image budget)

| Strategy | Class budget | Source images |
|---|---|---|
| ViT-base | none (baseline only) | none |
| Continued no-aug. | none; 384 extra original images per epoch | none |
| Uniform | equal: 128 / 128 / 128 | all training images of the class |
| Inverse-frequency | more to rarer classes: 291 / 45 / 48 | all training images of the class |
| Class-only | error-guided allocation | all training images of the class |
| Proposed (pair-aware) | error-guided allocation | lowest pair-margin 25% of the class |
| Random-pool matched | same as proposed | random pool of the same size |

Class budgets are healthy / early blight / late blight.

## Data

| Dataset | Role | Images | Source |
|---|---|---:|---|
| PlantVillage (potato classes) | Training, feedback, selection, lab test | 2,152 unique | [Kaggle: emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease) |
| Irish Potato Imagery Dataset (Tanzania) | Independent field test only | 58,707 valid of 58,709 | [Zenodo: 10.5281/zenodo.8286529](https://doi.org/10.5281/zenodo.8286529) |

Two early-blight field images could not be decoded and were excluded for every model. The datasets are not included in this repository; the notebook downloads them.

### PlantVillage split

| Split | Healthy | Early blight | Late blight | Total | Used for |
|---|---:|---:|---:|---:|---|
| Train | 96 | 616 | 584 | 1,296 | Training |
| Feedback | 24 | 144 | 156 | 324 | Error feedback (confusion matrix) |
| Selection | 16 | 96 | 104 | 216 | Checkpoint selection (macro-F1) |
| Test | 16 | 144 | 156 | 316 | Laboratory test |

## Results

### Field macro-F1 (%), 58,707 images per model

| Strategy | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD |
|---|---:|---:|---:|---:|
| ViT-base | 93.74 | 93.22 | 81.57 | 89.51 ± 6.88 |
| Continued no-aug. | 93.96 | 91.62 | 82.05 | 89.21 ± 6.31 |
| Uniform | 94.73 | 96.06 | 86.21 | 92.34 ± 5.34 |
| Inverse-frequency | 94.52 | 93.40 | 90.21 | 92.71 ± 2.24 |
| Class-only | 94.10 | 95.54 | 76.06 | 88.57 ± 10.85 |
| **Proposed (pair-aware)** | 94.46 | 96.16 | 74.68 | 88.43 ± 11.94 |
| Random-pool matched | 93.42 | 94.72 | 76.54 | 88.23 ± 10.14 |

Mean ± SD is over the three seeds (sample SD).

### Proposed method against each other strategy (macro-F1 points)

| Proposed minus… | Mean Δ | Min Δ | Max Δ | Seeds where proposed is higher |
|---|---:|---:|---:|---:|
| ViT-base | -1.08 | -6.89 | +2.94 | 2 of 3 |
| Continued no-aug. | -0.78 | -7.37 | +4.54 | 2 of 3 |
| Uniform | -3.90 | -11.53 | +0.10 | 1 of 3 |
| Inverse-frequency | -4.27 | -15.52 | +2.76 | 1 of 3 |
| Class-only | -0.13 | -1.38 | +0.62 | 2 of 3 |
| Random-pool matched | +0.21 | -1.85 | +1.44 | 2 of 3 |

### Error-guided allocation of the 384-image budget

| Seed | Healthy | Early blight | Late blight |
|---|---:|---:|---:|
| 42 | 0 | 102 | 282 |
| 123 | 0 | 0 | 384 |
| 2026 | 0 | 0 | 384 |

The healthy class received no augmented images in any seed, because the laboratory feedback set showed no healthy-class errors (24 of 24 correct). Seed 2026 was also the lowest field run for every strategy. Whether the missing healthy augmentation explains the seed-2026 drop has not been tested.

### Single-seed stage with CNN reference models (seed 42, field images)

| Model | Accuracy | Macro-F1 | Healthy recall | Early blight recall | Late blight recall |
|---|---:|---:|---:|---:|---:|
| ViT-base | 93.75 | 93.68 | 97.05 | 98.77 | 86.11 |
| Continued no-aug. | 93.91 | 93.87 | 95.35 | 99.03 | 88.05 |
| Uniform | 94.75 | 94.68 | 97.42 | 98.53 | 88.81 |
| Inverse-frequency | 94.65 | 94.58 | 97.32 | 98.63 | 88.54 |
| Class-only | 93.78 | 93.73 | 95.74 | 99.03 | 87.27 |
| Proposed (pair-aware) | 95.41 | 95.35 | 96.89 | 97.02 | 92.53 |
| ResNet-50 | 54.83 | 51.31 | 21.57 | 96.12 | 52.19 |
| EfficientNet-B0 | 37.15 | 31.68 | 68.09 | 7.23 | 32.25 |

In this first single-seed run the proposed method had the highest field macro-F1, and paired bootstrap intervals against each ViT strategy excluded zero (`results/single_seed_paired_bootstrap.csv`). The three-seed experiment above did not confirm this advantage.

## Limitations

- Only three training seeds; results vary strongly between seeds.
- The error signal comes from 324 laboratory images, while the target is field imagery.
- One field dataset and one transformer backbone.
- Per-class field metrics for the three-seed runs are in the exported results ZIP of the notebook and are not yet in `results/`.

## Repository structure

```
notebooks/   Colab notebook with all code and saved outputs
pipeline/    The same notebook cells exported as .py files, for reading
results/     Result tables (CSV/JSON) taken from the notebook outputs
figures/     Figures
scripts/     plot_field_results.py redraws the main figure from results/
```

`pipeline/` files 00–12 are the first single-seed run; `m01`–`m14` are the three-seed experiment. They share Colab runtime state and are not stand-alone scripts.

## How to run

1. Open `notebooks/potato_error_guided_augmentation.ipynb` in Google Colab and select a T4 GPU runtime.
2. Run the cells in order. The first cells mount Google Drive, ask for your `kaggle.json` token and download both datasets (about 8 GB) into `MyDrive/Potato_Disease_Research`.
3. Every training and evaluation cell saves after each step and resumes if the runtime disconnects. The last cell re-checks all stages and writes the final results ZIP.

To redraw the main figure locally:

```
pip install pandas matplotlib
python scripts/plot_field_results.py
```

Tested with PyTorch 2.11 and torchvision 0.26 on a Tesla T4.

## Citation

If you use this code or these results, please cite this repository (see `CITATION.cff`). Please also cite the two datasets.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses.
"# potato-disease-error-guided-augmentation" 
