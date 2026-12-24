# How image quality affects the detection of AI-generated images

Code for a controlled comparison of a basic CNN, ResNet-18, DeiT-small, ConvNeXt-Tiny and Swin-Tiny on CIFAKE (real CIFAR-10 images against Stable Diffusion 1.4 images, 32×32 pixels). The models are tested under 14 fixed image-quality conditions (JPEG, blur, noise, lower resolution) and, without extra training, on a small Tiny-GenImage sample.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL-NLP-Project2026/ai-image-detection-quality/blob/main/notebooks/final_project.ipynb)

## Main questions
1. How much does detection get worse when images are compressed, blurred, noisy or small?
2. Does training with degraded images (mixed-quality training) recover the loss?
3. Do convolutional networks and Vision Transformers behave differently?

## Setup in short
- Data: 20,000 training, 10,000 validation and 19,168 de-duplicated test images from CIFAKE, fixed splits (seed 42).
- Models: basic CNN (32×32, from scratch); ResNet-18, DeiT-small, ConvNeXt-Tiny and Swin-Tiny (ImageNet weights from `timm`, 224×224 input); ResNet-18 and DeiT-small from scratch; ResNet-18 and DeiT-small also at 112×112 for an input-size ablation.
- Training: 10 epochs, AdamW, cosine schedule, effective batch size 128, three seeds (0, 1, 2); clean training or mixed training (each image degraded with probability 0.5).
- Metric: AUROC (accuracy and F1 at the fixed threshold 0.5 are also reported).

## Key results (test AUROC, mean of three seeds)
| Model, training | Clean | Blur σ=1.0 | Resolution 8×8 |
|---|---|---|---|
| Basic CNN, clean | 0.982 | 0.710 | 0.723 |
| Basic CNN, mixed | 0.988 | 0.947 | 0.912 |
| ResNet-18, clean | 0.992 | 0.756 | 0.714 |
| ResNet-18, mixed | 0.996 | 0.983 | 0.959 |
| DeiT-small, clean | 0.995 | 0.886 | 0.803 |
| DeiT-small, mixed | 0.998 | 0.994 | 0.980 |
| ConvNeXt-Tiny, clean | 0.997 | 0.846 | 0.777 |
| ConvNeXt-Tiny, mixed | 0.998 | 0.994 | 0.976 |
| Swin-Tiny, clean | 0.998 | 0.855 | 0.745 |
| Swin-Tiny, mixed | 0.998 | 0.994 | 0.976 |

Blur and low resolution cause the largest losses; JPEG and noise cause small ones. Mixed training recovers most of the loss and makes the four pretrained models almost equal. On the external Tiny-GenImage sample every model is close to chance (AUROC 0.57 to 0.63) and only Stable Diffusion-like generators are detected well. All numbers are in `results/`.

## Repository layout
| Path | Content |
|---|---|
| `notebooks/01_data_and_degradations.ipynb` | Load CIFAKE, remove duplicates and leakage, make the fixed split and the 14 degraded test sets |
| `notebooks/02_train_and_evaluate.ipynb` | Basic CNN, and ResNet-18 and DeiT-small at 112×112 (clean and mixed training, three seeds, learning-rate grid) |
| `notebooks/03_external_evaluation_112.ipynb` | External evaluation of the notebook-02 models on Tiny-GenImage |
| `notebooks/04_curves_errors_gradcam.ipynb` | Curves, error analysis and Grad-CAM |
| `notebooks/05_near_duplicate_check.ipynb` | Near-duplicate search (dHash) of test images against training and validation images |
| `notebooks/06_collect_missing_results.ipynb` | Library versions, hardware and result tables from the saved files |
| `notebooks/07_new_models_224.ipynb` | ResNet-18, DeiT-small, ConvNeXt-Tiny and Swin-Tiny at 224×224, and the from-scratch runs |
| `notebooks/08_external_evaluation_224.ipynb` | External evaluation of the 224×224 models, per generator, with the data audit |
| `notebooks/final_project.ipynb` | Final notebook: short live demo (5-epoch CNN, clean vs mixed training) and all final result tables and figures, embedded |
| `scripts/` | Small cells that print the numbers used in the paper tables |
| `results/` | CSV files with all reported numbers and two figures |

## How to reproduce
1. Open the notebooks in Google Colab with a T4 GPU runtime and mount Google Drive; everything is saved in `MyDrive/dl_project`.
2. Run the notebooks in the order 01, 02, 03, 04, 05, 06, 07, 08. Each run saves a `result.json`; finished runs are skipped, so a notebook can continue after a disconnect.
3. The 224×224 series (notebook 07) takes about 12 GPU hours in total on the free Colab T4; its stages can be run on different days.
4. Seeds: 42 for splits and sampling, 0, 1 and 2 for model training.

## Data and licences
- CIFAKE (Kaggle / GitHub): no clear licence statement was found. It is used only for non-commercial coursework and is not redistributed here.
- Tiny-GenImage (validation split): CC BY-NC-SA 4.0, used only for evaluation and not included here.
- Code in this repository is under the MIT licence. Data and trained weights are not included.

## Limits
- One training generator (Stable Diffusion 1.4), 32×32 images and three seeds.
- The test degradations have the same types and levels as the mixed training, so the results show robustness to known damage, not to unseen damage.
- The learning rates of ResNet-18 and DeiT-small were tuned at 112×112 and reused at 224×224.
- The external sample is small (2,000 real, 1,995 generated images) and has a strong file-format bias: real images are JPEG and generated images are PNG.
