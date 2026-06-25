# UHPC Beam Shear Strength — GP Probabilistic Predictor

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-Under%20Review-orange.svg)]()

A probabilistic machine learning framework for predicting the **ultimate shear force (V_u) of UHPC beams**, featuring Gaussian process regression with automatic relevance determination (GP-ARD-RBF), calibrated prediction intervals, reliability-based design maps, and a real-time prediction GUI.

---

## Overview

This repository contains the dataset and GUI application accompanying the paper:

> **"Probabilistic Shear Capacity Prediction of UHPC Beams via Interpretable Gaussian Process Regression with Reliability-Based Design"**

Shear failure is the governing brittle limit state for UHPC beams, yet existing machine learning models return deterministic point estimates without calibrated uncertainty and provide no connection to structural reliability criteria. This framework deploys a GP-ARD-RBF model on a compiled database of 532 UHPC beam shear tests, delivering native posterior uncertainty, verified prediction interval coverage, and closed-form structural reliability indices — all without Monte Carlo integration.

### Key Features

- **GP-ARD-RBF Model**: 26-dimensional ARD kernel with per-feature length-scales resolving heterogeneous zero rates (0%–75.8%) and conditional non-linear interactions among geometry, reinforcement, and fibre variables
- **6 Engineered Features**: physically motivated composites encoding reinforcement mechanism contributions (V_fiber, V_stirrup, V_long, V_prestress) and geometric efficiency (Shear_depth, Section_eff)
- **Calibrated Prediction Intervals**: GP posterior variance decomposes into epistemic (reducible) and aleatoric (irreducible) components; PICP₉₀ = 89.5% vs Bootstrap-CatBoost 52.7% (−36.8 pp gap)
- **Statistically Rigorous Benchmarking**: 8 models evaluated over 30 independent 80/20 splits under Friedman–Nemenyi post-hoc framework with family-wise error control
- **Reliability-Based Design Maps**: analytical β = (μ\* − v_d) / σ\* contours over A_c–m space at two demand levels; iso-contours at β = 1.645 and β = 3.8 (fib Model Code 2020 target)
- **Multi-Method Interpretability**: ARD length-scales + GP-SHAP + GP-PDP-ICE with consistent cross-section-type stratification
- **Real-Time GUI** for structural design queries with probabilistic output and reliability assessment

### Model Performance (GP-ARD-RBF, 30-Run Results)

| Metric | Value |
|--------|-------|
| R² (mean ± SD) | 0.895 ± 0.055 |
| RMSE (mean ± SD) | 119.6 ± 28.4 kN |
| PICP₉₀ | 89.5% |
| PICP₉₅ | 92.6% |
| ECE | — |

GP-ARD-RBF enters a statistically non-separable top tier with five ensemble/boosting models (min. Nemenyi p = 0.626); ElasticNet and SVR fall significantly below this cluster.

---

## Repository Contents

This repository provides the **dataset** and **GUI application** to support reproducibility and practical use. The full analysis pipeline is described below for transparency.

```
UHPC-Shear-GP/
├── README.md
├── Shear strength_UHPC beams.xlsx   # 532 UHPC beam shear test records
└── vu_gp_gui.py                     # Probabilistic prediction GUI (customtkinter)
```

> **Note:** The complete analysis codebase will be made publicly available upon paper acceptance. The dataset and GUI are provided to support reproducibility and practical use. Analysis scripts are available upon reasonable request — see [Code Availability](#code-availability).

---

## Dataset

**File:** `Shear strength_UHPC beams.xlsx`

The dataset comprises **532 UHPC beam shear tests** compiled from published experimental literature, covering rectangular, I-section, and T-section members with diverse reinforcement and prestress configurations.

| Property | Value |
|----------|-------|
| Records | 532 |
| Section types | Rectangular (49.8%), I-section (40.0%), T-section (10.2%) |
| V_u range | 18.2 – 3053.0 kN |
| Mean V_u | 428.8 kN (SD 406.3 kN) |
| f_c range | 78 – 224 MPa |

### Raw Input Features (20)

| Group | Feature | Description | Unit |
|-------|---------|-------------|------|
| **Section Geometry** | h | Web depth | mm |
| | b | Web width | mm |
| | b_f1 | Upper flange width | mm |
| | t_f1 | Upper flange thickness | mm |
| | b_f2 | Lower flange width | mm |
| | t_f2 | Lower flange thickness | mm |
| | A_c | Gross cross-sectional area | mm² |
| **Longitudinal Steel** | ρ_l | Longitudinal reinforcement ratio | — |
| | f_sy | Longitudinal steel yield strength | MPa |
| **Prestress** | ρ_p | Prestress reinforcement ratio | — |
| | σ_p | Effective prestress parameter | — |
| **Transverse Steel** | s | Stirrup spacing | mm |
| | ρ_sv | Volumetric stirrup ratio | — |
| | f_sv | Stirrup yield strength | MPa |
| **UHPC Material** | f_c | Cylinder compressive strength | MPa |
| | ρ_f | Fibre volume fraction | vol.% |
| | l_f | Fibre length | mm |
| | d_f | Fibre diameter | mm |
| | λ_f | Fibre reinforcement index (ρ_f/100 × l_f/d_f) | — |
| **Loading** | m | Shear-span-to-depth ratio | — |

### Engineered Features (6, auto-computed)

| Feature | Expression | Physical Basis |
|---------|------------|---------------|
| V_fiber | λ_f × f_c | Fibre-matrix shear contribution |
| V_stirrup | ρ_sv × f_sv | Stirrup shear resistance |
| V_long | ρ_l × f_sy | Longitudinal arch action capacity |
| V_prestress | ρ_p × σ_p | Prestress-induced shear increment |
| Shear_depth | m × h | Absolute shear transfer depth |
| Section_eff | A_c / (b × h) | Cross-section shape efficiency |

---

## GUI Application

**File:** `vu_gp_gui.py`

A real-time probabilistic shear strength prediction interface built with `customtkinter`. The GUI loads the trained GP-ARD-RBF model (26 features, fitted on all 532 records) and delivers point prediction, calibrated uncertainty intervals, and a structural reliability index for any UHPC beam specification.

### Installation

```bash
pip install numpy scipy customtkinter openpyxl scikit-learn gpytorch
```

### Usage

Place `vu_gp_gui.py` and `Shear strength_UHPC beams.xlsx` in the same folder as the model files, then run:

```bash
python vu_gp_gui.py
```

### GUI Features

- **Five input panels**: Section Geometry (h, b, flanges, A_c), Longitudinal Reinforcement (ρ_l, f_sy), Prestress (ρ_p, σ_p), UHPC Material (f_c, ρ_f, l_f, d_f), Loading (m, stirrups)
- **Automatic feature engineering**: λ_f and all 6 composite features computed internally
- **Probabilistic output**:
  - Point prediction V_u (kN)
  - 90% and 95% prediction intervals
  - Epistemic uncertainty σ_ep and aleatoric uncertainty σ_al
- **Reliability assessment**: structural reliability index β with fib Model Code 2020 classification
- **Shear capacity grade**:

| Grade | V_u Range | Context |
|-------|-----------|---------|
| Very Low | < 100 kN | Lightly loaded members |
| Low–Moderate | 100–300 kN | Standard structural elements |
| Moderate | 300–600 kN | Medium-span beams |
| High | 600–1200 kN | Heavy structural members |
| Very High | ≥ 1200 kN | Deep prestressed girders |

- **Reliability classification** (β):

| Assessment | β Threshold | Code Reference |
|------------|-------------|----------------|
| Meets fib MC 2020 target | β ≥ 3.8 | fib Model Code 2020 |
| Meets 95% serviceability | β ≥ 1.645 | P(V_u ≥ v_d) ≥ 95% |
| Below serviceability target | β < 1.645 | — |

- **Out-of-range warnings**: flags inputs outside training database bounds
- **Built-in example**: representative rectangular UHPC beam (h = 400 mm, f_c = 150 MPa, ρ_f = 2.0%, m = 2.5)

---

## Full Analysis Pipeline

The complete framework comprises the following modules (available upon request):

### `gp_model.py` — GP-ARD-RBF Training and Benchmarking
Trains the GP-ARD-RBF model (29 hyperparameters: σ_f², 26 ARD length-scales ℓ_d, σ_n²) via Adam optimisation (η = 0.1, 300 iterations, 5 random restarts per split). Benchmarks against 7 deterministic baselines (ElasticNet, SVR, RandomForest, ExtraTrees, XGBoost, LightGBM, CatBoost) over 30 independent 80/20 splits (seeds 1–30).

**Outputs:** `gp_results_30splits.csv`, `baseline_results_30splits.csv`

### `statistical_comparison.py` — Friedman–Nemenyi Post-Hoc Testing
Applies the Friedman rank test (8 models × 30 blocks) and Nemenyi post-hoc pairwise comparisons with family-wise error control. Reports critical differences and identifies the statistically non-separable top tier.

**Outputs:** `friedman_results.csv`, `nemenyi_pvalues.csv`, `cd_diagram.png`

### `uncertainty_analysis.py` — Prediction Interval Calibration
Evaluates PICP at 90% and 95% nominal levels, MPIW, ECE (18 confidence levels), and NLL. Compares GP posterior intervals against Bootstrap-CatBoost (50 resamples × 5 splits). Decomposes predictive variance into epistemic and aleatoric components.

**Outputs:** `picp_results.csv`, `calibration_curves.png`, `uncertainty_decomposition.csv`

### `ard_shap_interpretability.py` — ARD Length-Scale and SHAP Attribution
Extracts per-dimension length-scales from 30 trained GP models (mean ± SD). Computes GP-SHAP via KernelExplainer (50-sample background, nsamples=100) on the full-dataset GP posterior. Reports Spearman rank correlation between ARD importance and mean absolute SHAP.

**Key finding:** A_c ranks first; ρ_f outranks λ_f (inverts FRC flexural pattern). Spearman ρ between ARD and SHAP is significant (p < 0.001).

**Outputs:** `ard_importance.csv`, `shap_values.csv`, `shap_beeswarm.png`

### `pdp_ice_analysis.py` — PDP and ICE Curves
Generates PDP+ICE curves for top features with GP posterior uncertainty bands. Sweeps composite features consistently (varying m updates Shear_depth; varying A_c updates Section_eff; varying f_c updates V_fiber). Stratifies ICE curves by section type (Rectangular, I-section, T-section).

**Outputs:** `pdp_ice_panels.png`

### `reliability_maps.py` — Structural Reliability Index Maps
Computes β = (μ\* − v_d) / σ\* analytically on a 60 × 60 A_c–m grid (24 remaining features fixed at dataset medians). Generates contour maps at v_d = 200 kN and v_d = 500 kN with iso-contours at β = 0, 1.645, and 3.8 (fib Model Code 2020).

**Outputs:** `reliability_map_200kN.png`, `reliability_map_500kN.png`, `beta_cdf_by_section.png`

---

## Results Summary

### Top-Tier Models (Friedman–Nemenyi, 30-Run R²)

| Rank | Model | Mean R² | RMSE (kN) | Nemenyi vs GP |
|------|-------|---------|-----------|---------------|
| Tier 1 | **GP-ARD-RBF** | **0.895 ± 0.055** | **119.6 ± 28.4** | reference |
| Tier 1 | XGBoost | 0.900 ± 0.046 | 117.2 ± 24.1 | p = 0.626 |
| Tier 1 | CatBoost | 0.897 ± 0.043 | 118.3 ± 22.8 | p = 0.626 |
| Tier 1 | ExtraTrees | 0.895 ± 0.046 | 120.1 ± 23.5 | p > 0.05 |
| Tier 1 | LightGBM | 0.893 ± 0.048 | 121.4 ± 24.9 | p > 0.05 |
| Tier 1 | RandomForest | 0.887 ± 0.049 | 125.8 ± 25.3 | p > 0.05 |
| Tier 2 | SVR | 0.842 ± 0.061 | 152.4 ± 31.7 | p < 0.05 |
| Tier 2 | ElasticNet | 0.778 ± 0.054 | 181.6 ± 33.2 | p < 0.05 |

### Probabilistic Calibration

| Method | PICP₉₀ | PICP₉₅ | MPIW₉₀ (kN) |
|--------|---------|---------|-------------|
| **GP-ARD-RBF** | **89.5%** | **92.6%** | — |
| Bootstrap-CatBoost | 52.7% | — | — |
| Gap | +36.8 pp | — | — |

### Key Interpretability Findings

| Method | Rank 1 | Rank 2 | Notable Inversion |
|--------|--------|--------|-------------------|
| ARD length-scales | A_c | Shear_depth | ρ_f > λ_f (vs. FRC flexure where composite outranks dosage) |
| GP-SHAP | A_c | Shear_depth | ρ_f > λ_f (Spearman ρ concordant, p < 0.001) |

---

## Dependencies

```
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=1.0.0
gpytorch>=1.9.0
torch>=2.0.0
customtkinter>=5.0.0
openpyxl>=3.0.0
matplotlib>=3.5.0
shap>=0.41.0
```

---

## Code Availability

> **The complete analysis codebase will be made publicly available upon paper acceptance.**

### Currently Available in This Repository

| File | Description |
|------|-------------|
| `Shear strength_UHPC beams.xlsx` | 532 UHPC beam shear test records |
| `vu_gp_gui.py` | Real-time probabilistic prediction GUI |

### Available Upon Request (Full Release After Acceptance)

| Script | Description |
|--------|-------------|
| `gp_model.py` | GP-ARD-RBF training and 7-baseline benchmarking |
| `statistical_comparison.py` | Friedman–Nemenyi post-hoc testing |
| `uncertainty_analysis.py` | PICP, ECE, NLL calibration analysis |
| `ard_shap_interpretability.py` | ARD length-scale extraction and GP-SHAP |
| `pdp_ice_analysis.py` | GP-PDP-ICE curves with uncertainty bands |
| `reliability_maps.py` | Analytical reliability index maps |

To request access before the full release, please contact us (see below) with your institutional affiliation, research purpose, and specific modules needed. We aim to respond within 5 business days.

---

## Experimental Environment

| Component | Specification |
|-----------|--------------|
| OS | Windows 11 |
| Python | 3.10+ |
| scikit-learn | 1.6.1 |
| GPyTorch | 1.9+ |
| SHAP | 0.46.0 |

---

## Citation

If you find this work useful, please cite our paper (details will be updated upon publication):

```bibtex
@article{uhpcshear2026,
  title   = {Probabilistic Shear Capacity Prediction of UHPC Beams via
             Interpretable Gaussian Process Regression with
             Reliability-Based Design},
  author  = {},
  journal = {Computer Modeling in Engineering \& Sciences},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions, dataset requests, or collaboration:

📧 **Email**: lucassivan@163.com

---

## Acknowledgements

We thank the authors of the original UHPC experimental studies whose published data were compiled to form the shear database used in this work. The dataset is used here solely for academic research purposes.
