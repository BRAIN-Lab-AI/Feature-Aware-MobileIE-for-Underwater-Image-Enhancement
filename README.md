# Feature-Aware MobileIE for Underwater Image Enhancement

**Layla Al Homoud, Rawad Alshubber, Hessah Alqahtani**  
Supervisor: **Dr. Muzammil Behzad**  
King Fahd University of Petroleum & Minerals (KFUPM)

## Final Project Submission

- [Final Report (PDF)](Final_Submission/Report/Feature_Aware_MobileIE_Report_Updated.pdf)
- [Editable LaTeX Package (ZIP)](Final_Submission/Report/Feature_Aware_MobileIE_LaTeX_Updated.zip)
- [Final Presentation (PowerPoint)](Final_Submission/Presentation/MobileIE_Final_Presentation.pptx)
- [Final Presentation (PDF)](Final_Submission/Presentation/MobileIE_Final_Presentation.pdf)

## Abstract

Underwater images are frequently degraded by color distortion, low contrast, and reduced visibility due to light absorption and scattering. We present **Feature-Aware MobileIE**, a lightweight underwater image enhancement framework that augments MobileIE training with a DICAM-inspired perceptual objective combining pixel-level reconstruction, structural similarity, and VGG19 feature supervision. The additional perceptual network is used only during training, preserving the lightweight MobileIE architecture at inference.

Experiments are conducted on the UIEB dataset using fixed training, validation, and held-out test splits. According to the team's final presentation, the final 200-epoch checkpoints favor the DICAM-inspired objective on seven of eight image-quality metrics, with the largest relative improvement in LPIPS (45.99% lower). The baseline retains a slightly lower MSE. Separately, controlled 100-main-epoch ablations with and without a 10-epoch warm-up stage show that warm-up yields a small validation-loss improvement for the DICAM objective but does not improve the baseline objective, while increasing training time in both settings. The additional perceptual supervision preserves the MobileIE inference architecture.

## Introduction

Underwater image enhancement is important for marine inspection, underwater robotics, environmental monitoring, and other vision tasks where visibility and color fidelity affect downstream analysis. Underwater images commonly suffer from wavelength-dependent absorption, scattering, low contrast, haze, and color casts.

This project builds on **MobileIE**, a lightweight image-enhancement architecture designed for resource-constrained deployment. Instead of increasing inference-time model size, we investigate whether stronger perceptual supervision during training can improve reconstruction quality while keeping the deployed MobileIE network unchanged.

## Research Question

Can a DICAM-inspired objective that adds **SSIM** and **VGG19 perceptual supervision** improve MobileIE underwater enhancement quality while preserving the same lightweight inference architecture?

## Project Goal

We compare:

1. **Baseline MobileIE** trained with the implemented MobileIE-style objective.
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
- lightweight reconstruction heads;
- DropBlock during warm-up.

The current experiments use **8 feature channels**.

### Baseline Loss

The baseline implementation combines:

[
L_{baseline}=L_{outlier}+L_{cosine}+2L_{PSNR}
]

where:
- `OutlierAwareLoss` adaptively weights pixel errors;
- cosine similarity encourages color/directional consistency;
- PSNR-based loss encourages reconstruction fidelity.

### DICAM-Inspired Perceptual Loss

The proposed training objective combines:

[
L_{DICAM}=L_1+L_{SSIM}+L_{VGG}
]

VGG19 is used **only during training** to extract perceptual features. It is not included in the deployed MobileIE model, so the inference architecture remains lightweight.

## Dataset

We use the **UIEB (Underwater Image Enhancement Benchmark)** paired dataset.

Current preprocessing:
- RGB loading;
- resize;
- `256 × 256` center crop;
- conversion to PyTorch tensors;
- matching degraded/reference pairs by filename.

The processed dataset contains **890 matched image pairs** and is split with a fixed seed into:
- **712 training pairs**
- **89 validation pairs**
- **89 test pairs**

The processed dataset archive is kept in the team Google Drive rather than committed to GitHub because the archive is approximately **192 MB**, above the normal GitHub file-size limit.

Dataset reference: [UIEB Benchmark](https://li-chongyi.github.io/proj_benchmark.html)

## Training Configuration

| Setting | Value |
|---|---:|
| Image size | 256 × 256 |
| Channels | 8 |
| Batch size | 4 |
| Seed | 42 |
| Warm-up epochs | 10 when enabled |
| Main epochs (warm-up ablation) | 100 |
| Final evaluation checkpoints (team presentation) | 200 |
| Warm-up learning rate | 1e-6 |
| Main learning rate | 1e-3 |
| LR scheduler | ReduceLROnPlateau |
| LR factor | 0.5 |
| LR patience | 4 |
| Warm-up block size | 3 |
| Drop probability | 0.5 |
| Ablation runtime | CUDA / Tesla T4 |

## Evaluation Metrics

The project evaluates enhanced images with:
- **MAE** — lower is better;
- **PSNR** — higher is better;
- **SSIM** — higher is better;
- **LPIPS** — lower is better.

The final presentation additionally reports **MSE** (lower is better), **PCQI**, **UCIQE**, and **UIQM** (higher is better).

## Final Evaluation: 200-Epoch Checkpoints

The following results are reported in the [final report](Final_Submission/Report/Feature_Aware_MobileIE_Report_Updated.pdf) and [final presentation](Final_Submission/Presentation/MobileIE_Final_Presentation.pdf). They are distinct from the earlier test results and the 100-main-epoch warm-up ablation.

| Metric | Baseline | DICAM-inspired |
|---|---:|---:|
| PSNR ↑ (dB) | 21.532 | 21.896 |
| SSIM ↑ | 0.844 | 0.893 |
| LPIPS ↓ | 0.223 | 0.121 |

The presentation reports improvements of 1.69% in PSNR, 5.84% in SSIM, 45.99% lower LPIPS, 6.93% in PCQI, 3.46% in UCIQE, 1.78% in UIQM, and 0.53% lower MAE. MSE is the only metric favoring the baseline (1.12% lower). Percentages are taken from the presentation and may differ from calculations using rounded table values. Published MobileIE and DICAM results are reference-only because evaluation protocols may differ.

The final presentation is the source for these 200-epoch figures; the corresponding raw metric files and checkpoints have not been independently verified for this README update.

## Earlier DICAM Test Results

The earlier DICAM evaluation on the fixed 89-image held-out test set is retained below for historical reference; it is not the final 200-epoch comparison.

| Metric | Result |
|---|---:|
| MAE | **0.07175** |
| PSNR | **22.21 dB** |
| SSIM | **0.8992** |
| LPIPS | **0.1123** |

The complete row is stored in `results/dicam_test_metrics.csv`.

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
- For the **DICAM loss**, warm-up produced a small validation-loss improvement but increased training time.
- Warm-up is therefore **objective-dependent** rather than universally beneficial.

> Validation-loss values should be compared **within the same loss function**, not directly between baseline and DICAM, because the objectives have different numerical scales.

Full results:
- `results/warmup_vs_no_warmup_100_epochs.csv`
- `results/warmup_vs_no_warmup_100_epochs_summary.csv`
- `results/test_images.csv`

## Repository Structure

```text
.
├── 01_dataset_and_losses.py
├── 02_mobileie.py
├── 03_trainer.py
├── 04_checkpoint.py
├── 05_main.py
├── notebooks/
│   ├── MobileIE_Dicam_Experiments.ipynb
│   ├── MobileIE_Dicam_Extra_Metrics.ipynb
│   ├── MobileIE_Warmup_Execution_Comparison.ipynb
│   ├── MobileIE_Warmup_Execution_Comparison_100_Epochs.ipynb
│   └── MobileVGG_Eval_Metrics_Completed_Warmup_100Epochs.ipynb
├── results/
│   ├── dicam_test_metrics.csv
│   ├── test_images.csv
│   ├── warmup_vs_no_warmup_100_epochs.csv
│   └── warmup_vs_no_warmup_100_epochs_summary.csv
├── Final_Submission/
│   ├── Report/
│   │   ├── Feature_Aware_MobileIE_Report_Updated.pdf
│   │   ├── Feature_Aware_MobileIE_LaTeX_Updated.zip
│   │   └── README.md
│   └── Presentation/
│       ├── MobileIE_Final_Presentation.pptx
│       ├── MobileIE_Final_Presentation.pdf
│       └── README.md
├── LICENSE
├── PROJECT_LINKS.md
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/BRAIN-Lab-AI/Feature-Aware-MobileIE-for-Underwater-Image-Enhancement.git
cd Feature-Aware-MobileIE-for-Underwater-Image-Enhancement
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get the dataset

Download the processed **UIEB_256.zip** archive from the shared project Google Drive listed in `PROJECT_LINKS.md`.

After extraction, the expected local structure is:

```text
UIEB_256/
├── raw/
└── reference/
```

### 4. Use the notebooks

Open a notebook from `notebooks/` in Google Colab and follow its cells. The notebooks preserve the team's actual workflow, completed experiments, and evaluation outputs.

### Notebook Guide

- `MobileIE_Dicam_Experiments.ipynb` — main baseline/DICAM experiment pipeline.
- `MobileIE_Dicam_Extra_Metrics.ipynb` — DICAM evaluation with additional image-quality metrics.
- `MobileIE_Warmup_Execution_Comparison.ipynb` — original warm-up/execution comparison workflow.
- `MobileIE_Warmup_Execution_Comparison_100_Epochs.ipynb` — full 100-main-epoch warm-up vs no-warm-up experiment notebook.
- `MobileVGG_Eval_Metrics_Completed_Warmup_100Epochs.ipynb` — lightweight analysis notebook for the completed 100-epoch runs, plots, summaries, and CSV export without retraining.

The corresponding Google Colab links are listed in `PROJECT_LINKS.md`.

## Core Files

- `01_dataset_and_losses.py` — UIEB paired dataset loader, baseline loss, DICAM-inspired perceptual loss, and warm-up loss.
- `02_mobileie.py` — lightweight MobileIE model, FST blocks, attention modules, and DropBlock.
- `03_trainer.py` — warm-up/main training loops, validation, scheduler, training history, and checkpoint saving.
- `04_checkpoint.py` — atomic checkpoint save/load utilities.
- `05_main.py` — deterministic dataset split, DataLoaders, dependency checks, and experiment orchestration.

## Checkpointing

Training supports:
- `warmup_latest.pt`
- `main_latest.pt`
- `main_best.pt`

The best checkpoint is selected using validation loss. Model checkpoints are intentionally ignored by Git via `.gitignore`.

## Project Status

Completed:
- UIEB data preparation;
- MobileIE implementation;
- baseline objective implementation;
- DICAM-inspired perceptual objective;
- checkpointing and resume logic;
- fixed train/validation/test split;
- held-out test evaluation;
- MAE / PSNR / SSIM / LPIPS evaluation;
- warm-up vs no-warm-up ablation;
- 100-main-epoch warm-up comparison;
- final 200-epoch evaluation reported in the team presentation;
- execution-time comparison;
- repository CSV results;
- experiment notebooks and documentation;
- final report and presentation in editable and PDF formats.

Ongoing / future work:
- broader visual comparison examples;
- protocol-aligned comparison against published/original MobileIE results;
- further evaluation on additional underwater datasets.

## Project Links

See `PROJECT_LINKS.md` for the team's Google Colab and Google Drive resources.

## Reference Paper

**MobileIE: An Extremely Lightweight and Effective ConvNet for Real-Time Image Enhancement on Mobile Devices**  
[arXiv:2507.01838](https://arxiv.org/abs/2507.01838)

## Reference GitHub

Official MobileIE implementation:  
[AVC2-UESTC/MobileIE](https://github.com/AVC2-UESTC/MobileIE)

## Reference Dataset

UIEB:  
[Underwater Image Enhancement Benchmark](https://li-chongyi.github.io/proj_benchmark.html)

## Reproducibility Note

The repository preserves the experiment configuration, fixed split seed, evaluation protocol, results workflow, and warm-up ablation settings used in the current project. VGG19 feature extraction is a **training-only** component; the deployed inference model remains the compact MobileIE network.
