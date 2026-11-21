# Feature-Aware MobileIE for Underwater Image Enhancement

**Layla Al Homoud, Rawad Alshubber, Hessah Alqahtani**  
Supervisor: **Dr. Muzammil Behzad**  
King Fahd University of Petroleum & Minerals (KFUPM)

## Abstract

Underwater images are frequently degraded by color distortion, low contrast, and reduced visibility due to light absorption and scattering. We present **Feature-Aware MobileIE**, a lightweight underwater image enhancement framework that augments MobileIE training with a DICAM-inspired perceptual objective combining pixel-level reconstruction, structural similarity, and VGG19 feature supervision. The additional perceptual network is used only during training, preserving the lightweight MobileIE architecture at inference.

Experiments are conducted on the UIEB dataset using fixed training, validation, and held-out test splits. Our current evaluation shows that the DICAM-trained model achieves slightly better image-quality metrics than the baseline model, supporting our hypothesis that VGG-based perceptual supervision can improve enhancement quality without increasing inference-time model complexity. The DICAM model achieves **MAE 0.07175**, **PSNR 22.21 dB**, **SSIM 0.8992**, and **LPIPS 0.1123** on 89 held-out test images. We additionally perform controlled 100-epoch ablations with and without a 10-epoch warm-up stage. Warm-up yields a small validation-loss improvement for the DICAM objective but does not improve the baseline objective, while increasing training time in both settings. These results support feature-aware perceptual supervision as a promising direction for improving lightweight underwater image enhancement while retaining MobileIE's efficient inference design.

## Introduction

Underwater image enhancement is important for marine inspection, underwater robotics, environmental monitoring, and other vision tasks where visibility and color fidelity directly affect downstream analysis. Underwater images commonly suffer from wavelength-dependent absorption, scattering, low contrast, and color casts.

This project builds on **MobileIE**, a lightweight image-enhancement architecture designed for resource-constrained deployment. Instead of increasing inference-time model size, we investigate whether stronger perceptual supervision during training can improve reconstruction quality while keeping the deployed MobileIE network unchanged.

## Problem Statement

Lightweight enhancement models must balance image quality and computational efficiency. Pixel-level reconstruction objectives can optimize numerical similarity while missing some perceptually important structure and texture. Our project studies whether a **DICAM-inspired VGG19 perceptual loss** can improve MobileIE training without adding VGG19 or other heavy components to inference.

## Project Goal

The main goal is to compare:

1. **Baseline MobileIE** trained with the original MobileIE-style objective.
2. **Feature-Aware MobileIE** trained with a DICAM-inspired perceptual objective.

The comparison focuses on:
- quantitative image-quality metrics;
- qualitative enhancement behavior;
- convergence;
- warm-up effects;
- training-time trade-offs;
- preservation of lightweight inference.

## Method

### Base Model: MobileIE

The implementation uses a compact MobileIE-style network with:
- Feature Self-Transformation (FST) blocks;
- channel attention;
- spatial attention;
- a lightweight reconstruction tail;
- DropBlock during warm-up.

The model uses **8 feature channels** in the current experiments.

### Baseline Loss

The baseline training objective follows the implemented MobileIE loss:

[
L_{\text{baseline}}
=
L_{\text{outlier}}
+
L_{\text{cosine}}
+
2L_{\text{PSNR}}
]

where:
- `OutlierAwareLoss` adaptively weights pixel errors;
- cosine similarity encourages color/directional consistency;
- PSNR-based loss encourages reconstruction fidelity.

### DICAM-Inspired Perceptual Loss

The proposed training objective combines:

[
L_{\text{DICAM}}
=
L_1
+
L_{\text{SSIM}}
+
L_{\text{VGG}}
]

The VGG19 network is used **only during training** for feature extraction. It is not part of the deployed MobileIE model, so inference complexity remains unchanged.

## Dataset

We use the **UIEB (Underwater Image Enhancement Benchmark)** paired dataset.

Current preprocessing:
- RGB loading;
- resize;
- `256 × 256` center crop;
- conversion to PyTorch tensors;
- matched degraded/reference pairs by filename.

The processed dataset contains **890 matched image pairs** and is split with a fixed seed into:
- **712 training pairs**
- **89 validation pairs**
- **89 test pairs**

Dataset reference: [UIEB Benchmark](https://li-chongyi.github.io/proj_benchmark.html)

## Training Configuration

| Setting | Value |
|---|---:|
| Image size | 256 × 256 |
| Channels | 8 |
| Batch size | 4 |
| Seed | 42 |
| Warm-up epochs | 10 when enabled |
| Main epochs | 100 |
| Warm-up learning rate | 1e-6 |
| Main learning rate | 1e-3 |
| LR scheduler | ReduceLROnPlateau |
| LR factor | 0.5 |
| LR patience | 4 |
| Warm-up block size | 3 |
| Drop probability | 0.5 |
| Runtime used for ablation | CUDA / Tesla T4 |

## Evaluation Metrics

The project evaluates enhanced images with:
- **MAE** — lower is better;
- **PSNR** — higher is better;
- **SSIM** — higher is better;
- **LPIPS** — lower is better.

Additional exploratory metrics implemented in the evaluation notebook include MSE, PCQI, and UCIQE.

## Current DICAM Test Results

The best DICAM-trained model was evaluated on the fixed 89-image held-out test set.

| Metric | Result |
|---|---:|
| MAE | **0.07175** |
| PSNR | **22.21 dB** |
| SSIM | **0.8992** |
| LPIPS | **0.1123** |

These results are consistent with the current observation that the DICAM-inspired VGG supervision provides a small improvement over the baseline evaluation while keeping the inference architecture lightweight.

## Warm-up Ablation: 100 Main Epochs

We ran four controlled experiments:

1. Baseline + 10 warm-up epochs + 100 main epochs
2. Baseline + 100 main epochs without warm-up
3. DICAM + 10 warm-up epochs + 100 main epochs
4. DICAM + 100 main epochs without warm-up

All runs use the same dataset split and core settings.

| Experiment | Warm-up | Best Val Loss | Best Main Epoch | Execution Time |
|---|---:|---:|---:|---:|
| Baseline | 10 | 0.649327 | 96 | 1072.91 s |
| Baseline | 0 | **0.646682** | 88 | **1003.14 s** |
| DICAM | 10 | **0.480595** | 100 | 3065.51 s |
| DICAM | 0 | 0.482681 | 99 | **2847.14 s** |

### Warm-up Observation

- For the **baseline loss**, warm-up did not improve the best validation loss and increased total training time.
- For the **DICAM loss**, warm-up produced a small validation-loss improvement but also increased training time.
- The effect of warm-up is therefore **objective-dependent** rather than universally beneficial.

> Validation-loss magnitudes should be compared **within the same loss function**, not directly between baseline and DICAM, because the two objectives operate on different numerical scales.

Full epoch-by-epoch results are available in:
- `results/warmup_vs_no_warmup_100_epochs.csv`
- `results/warmup_vs_no_warmup_100_epochs_summary.csv`

## Repository Structure

```text
.
├── 01_dataset_and_losses.py
├── 02_mobileie.py
├── 03_trainer.py
├── 04_checkpoint.py
├── 05_main.py
├── UIEB_256/
│   ├── raw/
│   └── reference/
├── notebooks/
│   ├── MobileIE_Dicam_Experiments_GitHub.ipynb
│   ├── MobileIE_Dicam_Extra_Metrics_GitHub.ipynb
│   └── MobileIE_Warmup_Execution_Comparison_GitHub.ipynb
├── results/
│   ├── test_images.csv
│   ├── warmup_vs_no_warmup_100_epochs.csv
│   └── warmup_vs_no_warmup_100_epochs_summary.csv
├── requirements.txt
└── README.md
```

## Running the Project in Google Colab

The notebooks are configured to load the project directly from GitHub rather than Google Drive.

1. Open one of the notebooks in Google Colab.
2. Select a GPU runtime if training is required.
3. Run the setup cell. It clones this repository.
4. The notebook uses:
   - `UIEB_256/raw` as degraded input images;
   - `UIEB_256/reference` as target images.
5. Run the remaining cells in order.

The numbered Python modules are copied to importable runtime names by the notebook setup cell.

## Core Files

- `01_dataset_and_losses.py` — UIEB paired dataset loader, baseline loss, DICAM-inspired perceptual loss, and warm-up loss.
- `02_mobileie.py` — lightweight MobileIE model, FST blocks, attention modules, and DropBlock.
- `03_trainer.py` — warm-up/main training loops, validation, scheduler, history, and checkpoint saving.
- `04_checkpoint.py` — atomic checkpoint save/load utilities.
- `05_main.py` — deterministic dataset split, DataLoaders, dependency checks, and training orchestration.

## Checkpointing

Training supports:
- `warmup_latest.pt`
- `main_latest.pt`
- `main_best.pt`

The best checkpoint is selected using validation loss.

## Project Status

Completed:
- UIEB data preparation
- MobileIE implementation
- baseline objective implementation
- DICAM-inspired perceptual objective
- checkpointing and resume logic
- fixed train/validation/test split
- held-out test evaluation
- PSNR / SSIM / LPIPS / MAE evaluation
- warm-up vs no-warm-up ablation
- 100-main-epoch comparison
- execution-time comparison
- repository-ready CSV results

Ongoing / future work:
- broader visual comparison examples;
- final comparison against published/original MobileIE reference results where protocol alignment permits;
- paper/report finalization.

## Project Documents

Project notebooks and experiment outputs are included in this repository. Presentation and paper files can be added to a `docs/` folder when finalized.

## Reference Paper

**MobileIE: A Lightweight and Efficient Model for Image Enhancement**  
[arXiv:2507.01838](https://arxiv.org/abs/2507.01838)

## Reference GitHub

Official MobileIE implementation:  
[AVC2-UESTC/MobileIE](https://github.com/AVC2-UESTC/MobileIE)

## Reference Dataset

UIEB:  
[Underwater Image Enhancement Benchmark](https://li-chongyi.github.io/proj_benchmark.html)

## Reproducibility Note

The repository preserves the experiment configuration, fixed split seed, evaluation protocol, checkpoints/results workflow, and warm-up ablation settings used in the current project. VGG19 feature extraction is a **training-only** component; the deployed inference model remains the compact MobileIE network.
