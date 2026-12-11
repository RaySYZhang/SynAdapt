# SynAdapt: Quad-Adaptive Multimodal Learning for Cross-Cohort Anticancer Drug Synergy Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation, verified multi-cohort benchmark evidence, and post-hoc pharmacological analysis suite for **SynAdapt** — a quad-adaptive multimodal deep learning framework for out-of-distribution (OOD) anticancer drug synergy prediction across heterogeneous screening cohorts.

---

## Overview

Anticancer drug combination screening cohorts vary dramatically in drug diversity, cell-line coverage, and label missingness (from dense 0%-masked screens such as **ALMANAC-COSMIC** and **ONEIL-COSMIC** to 67.4%-masked large-scale repositories such as **DrugComb**). **SynAdapt** addresses cross-cohort distribution shift and strict entity-level OOD generalization through four coordinated adaptation mechanisms:

1. **Adapt 1 — Orthogonal Modality Adaptation**: Integrates chemical descriptors ($D$), frozen MoLFormer-XL SMILES embeddings ($M$), and train-only Ridge-orthogonalized offline LLM pharmacology embeddings ($L_\perp = \text{Norm}(L - [M, 1]W)$) via a decoupled 2-way simplex gate $(w_D, w_M)$ and bounded text gate $w_L$.
2. **Adapt 2 — Biological Adaptation**: Models symmetric drug–drug–cell three-way interactions through a **Symmetric Bilinear Cellular Modulator + Residual FiLM** conditioned on COSMIC gene expression ($h_G$), followed by a strictly **permutation-invariant readout** and a $K=3$ GEGLU deep ensemble.
3. **Adapt 3 — Epistemic Regime Adaptation**: Dynamically blends the direct multimodal ensemble logit ($z_{\text{dir}}$) with a frozen, Platt-calibrated symmetric BaseTower ($z_{\text{base}}$) using an uncertainty-aware epistemic regime gate ($\beta$).
4. **Adapt 4 — Cohort-Quality Adaptation (`CohortProfile`)**: Computes zero-tuning closed-form priors ($\lambda_{\text{aux}}, \beta_0$) directly from cohort drug count ($n_d$) and mask rate ($r_u$) to stabilize sparse cohorts without manual hyperparameter sweeps.

<p align="center">
  <img src="figures/Fig2_SynAdapt_Architecture.png" alt="SynAdapt Quad-Adaptive Architecture" width="96%">
</p>

---

## Key Highlights

- **Cross-Cohort OOD Pareto Dominance**: Across **78 strict entity-level OOD evaluation units** (3 seeds: `42, 123, 3407`), SynAdapt is the only model ranking **#1 simultaneously in Cell-OOD AP and Drug-Overall AP** across all three benchmarks (ALMANAC-COSMIC, ONEIL-COSMIC, DrugComb), achieving 11/11 wins on ALMANAC-COSMIC.
- **Strict Permutation Invariance**: Exact order-invariance $\text{PCC} = 1.000000$ and $\max|\Delta p| = 0.00$ across all three cohorts.
- **Zero-Leakage Validation Ledger**: Disjoint-cell validation splits separate early stopping & Platt calibration (`Stop Split`) from model selection & $0.5\times$ damping (`Decision Split`).
- **Actionable Pharmacological Utility**: Outperforms baselines on **82/91 (90.1%)** unseen cancer cell lines, achieves up to **26.7×** Top-1% wet-lab enrichment on DrugComb (91.1% hit rate), and supports uncertainty-guided selective abstention.

<p align="center">
  <img src="figures/Fig1_Experimental_Pipeline.png" alt="SynAdapt Experimental Pipeline" width="96%">
</p>

---

## Repository Structure

```text
SynAdapt/
├── model/                          # Core SynAdapt model, training & zero-leakage selection
│   ├── synadapt/
│   │   ├── backbone.py             # Symmetric BaseTower (DSN + SPN) & monotonic Platt calibration
│   │   ├── cohort_profile.py       # Zero-tuning closed-form CohortProfile priors
│   │   ├── common.py               # Shared utilities & deterministic seeding
│   │   ├── data.py                 # Strict entity-level OOD splitting & zero-leakage checks
│   │   ├── driver.py               # 78-unit 3-seed evaluation loop
│   │   ├── metrics.py              # AP, AUROC, F1, MCC, Brier & ranking metrics
│   │   ├── model.py                # SynAdaptMember, BilinearCellularModulator, GEGLUMLP, SynAdaptModel
│   │   ├── molformer.py            # MoLFormer-XL embedding extraction & caching
│   │   ├── selection.py            # Disjoint-cell validation ledger & 0.5x damping
│   │   └── train.py                # Multi-task training loop (BCE + Huber + Rank + L2 gate)
│   ├── config.example.json         # Example training & evaluation configuration
│   ├── gpu_selector.py             # Multi-GPU selection helper
│   ├── preflight.py                # Environment & data preflight check
│   ├── run_train.sh                # Training entrypoint script
│   ├── status.py                   # Run progress monitor
│   └── test_core_contracts.py      # Unit & contract tests for core model
├── analysis/                       # Post-hoc analysis & publication figure scripts
│   ├── bio_metrics_utils.py        # Bio-pharmacology & selective-prediction utilities
│   ├── run_bio_discussion_analysis.py
│   ├── run_extended_metrics.py     # 8-metric thresholded evaluation
│   ├── run_embedding_and_symmetry_vis.py
│   ├── generate_fig1_fig2_vector.py # Editable SVG schematic generator (Fig 1 & Fig 2)
│   ├── generate_main_figures_3_5.py # Fig 3 & Fig 5
│   ├── make_fig4_ablation.py       # Fig 4
│   ├── make_fig6_representation_and_symmetry.py # Fig 6
│   ├── generate_fig7_bio_discussion.py # Fig 7
│   └── test_analysis_contracts.py  # Unit tests for analysis pipeline
├── data/                           # Verified 3-seed benchmark, ablation, telemetry & bio-pharmacology CSVs
├── figures/                        # Publication-ready figures (Fig 1–7, Fig S1–S2)
├── docs/
│   └── LARGE_FILES_UPLOAD_MANIFEST.md # External hosting guide for large checkpoints & raw matrices
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/RaySYZhang/SynAdapt.git
cd SynAdapt
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify Installation (Unit & Contract Tests)

```bash
python model/test_core_contracts.py
python analysis/test_analysis_contracts.py
```

### 3. Training & Full Evaluation

1. Prepare external pretrained weights and benchmark feature matrices according to [docs/LARGE_FILES_UPLOAD_MANIFEST.md](docs/LARGE_FILES_UPLOAD_MANIFEST.md).
2. Copy `model/config.example.json` to `model/config.json` and set your local data paths.
3. Launch training:
   ```bash
   bash model/run_train.sh
   ```

### 4. Reproduce Post-Hoc Analyses & Figures (CPU-Only)

All aggregated CSV/JSON tables needed to reproduce the paper's main figures are already included in `data/`:

```bash
python analysis/generate_main_figures_3_5.py
python analysis/make_fig4_ablation.py
python analysis/make_fig6_representation_and_symmetry.py
python analysis/generate_fig7_bio_discussion.py
```

---

## License

This project is released under the [MIT License](LICENSE).
