# Image quality and the detection of AI-generated images (CNN vs. Vision Transformer)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL-NLP-Project2026/ai-image-detection-quality/blob/main/notebooks/final_project.ipynb)

Code, configuration and result files for a course project that measures how JPEG compression, blur, noise and lower resolution change the detection of AI-generated images on CIFAKE (32×32 images), and whether training with degraded images ("mixed-quality training") improves robustness. Models: a basic CNN (baseline), ResNet-18, DeiT-small, ConvNeXt-Tiny, Swin-Tiny and EfficientNet-B0, each trained with clean or mixed-quality images and three seeds (0, 1, 2).

The repository contains code and result tables only. It has no datasets, no model weights and no report files.

## Layout

| Path | Content |
|---|---|
| `notebooks/` | Colab notebooks 01 to 08 (data, training, external evaluation, error analysis), `12_efficientnet_b0`, `13_unseen_degradations_thresholds_figures`, and `final_project` (short demo) |
| `src/` | `degradations.py` (JPEG, blur, noise, resolution) and `exp_utils.py` (models, training and evaluation functions used by the notebooks) |
| `configs/experiment_config.json` | Data split, the 14 test conditions, degradation parameters, training settings, learning-rate grids, external evaluation |
| `analysis/` | Scripts that rebuild every table from the saved result files (no GPU needed) |
| `results/run_files/` | For each of the 70 training runs: `result.json` (configuration, best epoch, validation curve, training time, test metrics) and `test_probs.npz` (predicted probabilities for the 14 test conditions) |
| `results/extra/` | Output of notebook 13: validation probabilities, probabilities on nine unseen degradation types, the 224×224 error figures |
| `results/tables/` | Tables written by the analysis scripts |
| `results/labels/` | Labels of the 19,168 test images |
| `scripts/` | Small export cells used to collect results in Colab |

## Reproduce the tables without a GPU

```bash
pip install numpy pandas scipy scikit-learn
python analysis/make_tables.py                      # AUROC per condition, mean over 14 conditions, run manifest
python analysis/bootstrap_ci.py --reps 1000         # 95% bootstrap intervals and paired differences
python analysis/calibration.py                      # Brier score, ECE, AUPRC, false-positive / false-negative rate
python analysis/thresholds.py results/extra/runs    # validation-selected threshold versus 0.5
```

The intervals measure the sampling of the test images only. They do not include the variation between training runs, so a difference is treated as supported only if the interval excludes zero and all three seeds agree in sign.

## Re-run the experiments (Google Colab, GPU)

1. Open the notebooks in the order 01, 02, 03, 04, 05, 06, 07, 08, 12, 13. Each notebook mounts Google Drive, writes to `dl_project/` and skips runs that are already finished.
2. Notebook 01 downloads CIFAKE, removes exact duplicates and builds the split and the 14 test conditions with the fixed seed 42. Notebook 03 needs the Tiny-GenImage validation split (see the notebook for the source).
3. Each training run saves `model.pt` (best-epoch weights) next to `result.json`. Weights are not stored in this repository because of their size; running notebooks 02, 07 and 12 recreates them (about 14 GPU hours on a Colab T4 for all 70 runs; notebook 13 needs about 20 to 25 minutes per three seeds).
4. Training logs: `result.json` holds the validation AUROC after every epoch and the training time. Training loss per epoch and library versions are saved inside `result.json` only for runs made with notebook 12 (EfficientNet-B0).

## Main results (test AUROC, mean over the 14 conditions, mean of three seeds)

| Model | Clean-trained | Mixed-trained |
|---|---|---|
| Basic CNN | 0.889 | 0.969 |
| ResNet-18 | 0.911 | 0.988 |
| EfficientNet-B0 | 0.931 | 0.993 |
| ConvNeXt-Tiny | 0.941 | 0.994 |
| Swin-Tiny | 0.944 | 0.995 |
| DeiT-small | 0.952 | 0.995 |

Mixed-quality training made the pretrained models almost equal and kept most of the performance on nine degradation types that were never used in training (mean AUROC 0.96 to 0.98 against 0.85 to 0.92 after clean training). On a small external sample from other generators all models were close to chance (AUROC 0.57 to 0.63).

## Limitations

- 32×32 images and one training generator (Stable Diffusion 1.4); the external sample is small and has a measured file-format and size bias.
- Three seeds; the learning rate was chosen on seed 0 and reused for seeds 1 and 2.
- On the external sample EfficientNet-B0 behaved like the other models (clean AUROC 0.583 clean-trained, 0.600 mixed-trained); per-condition values are in `results/tables/external_accuracy_f1.csv` and per-generator values in `results/tables/external_per_generator_clean.csv`.
- The licence of the CIFAKE data was not verified; the data are not redistributed here.

## Licence

The code is released under the licence in `LICENSE`. Datasets and pretrained weights keep their own licences.
