# Alzheimer’s Disease Benchmark Analysis

[![Language: R](https://img.shields.io/badge/Language-R-254463?style=flat-square)](scripts/ML_design.R) [![Models: 7](https://img.shields.io/badge/Models-7-08776F?style=flat-square)](#main-results) [![Validation: 5 folds](https://img.shields.io/badge/Validation-5%20folds-525968?style=flat-square)](#study-overview)

Seven classifiers were evaluated on the same held-out records. **LightGBM** ranked highest on AUROC (0.873) and AUPRC (0.811). Naive Bayes illustrates why ranking alone is insufficient: at the chosen cutoff it detected every positive case but classified every negative case as positive too.

This is Hongyao Yang’s R analysis for the BIO215 group capstone at Xi’an Jiaotong-Liverpool University. The study uses one public dataset and does not establish clinical validity.

[Results](#main-results) · [SHAP](#model-interpretation) · [Run](#run-the-analysis) · [Dataset](#data-source)

## Main results

![Hold-out AUROC and AUPRC for seven R models](figures/holdout_benchmark.png)

The hold-out leaderboard reports both ranking and threshold-dependent metrics:

| Model | AUROC | AUPRC | Sensitivity | Specificity | Accuracy |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.873 | 0.811 | 0.870 | 0.691 | 0.807 |
| Random forest | 0.868 | 0.796 | 0.874 | 0.651 | 0.795 |
| Naive Bayes | 0.865 | 0.799 | 1.000 | 0.000 | 0.646 |
| Elastic net | 0.825 | 0.745 | 0.899 | 0.480 | 0.751 |
| Logistic regression | 0.822 | 0.748 | 0.834 | 0.572 | 0.741 |
| SVM | 0.813 | 0.741 | 0.848 | 0.572 | 0.751 |
| kNN | 0.682 | 0.535 | 0.874 | 0.322 | 0.678 |

These values are stored in [the hold-out leaderboard](results/leaderboard_test_final.csv). They describe this
specific split and should not be interpreted as external clinical validation.

The full group report also evaluates a Python TabNet model and describes a
Shiny application and an R package. Their source code is not present in this
folder, so they are not claimed as reproducible components of this repository.

## Model interpretation

![LightGBM SHAP summary with ADL and MMSE as the leading features](figures/SHAP_Summary_LightGBM_LogOdds.png)

The saved SHAP analysis explains LightGBM scores in log-odds using the full
dataset. ADL and MMSE have the largest mean absolute contributions in this
analysis. The figure describes the fitted model's behaviour.

## Study overview

All seven models use the same stratified split:

- 80% training data
- 20% independent hold-out test data
- Five-fold stratified cross-validation within the training set

`PatientID`, `DoctorInCharge`, and `FunctionalAssessment` are removed before
training. Pulse pressure is derived as:

```text
PulsePressure = SystolicBP - DiastolicBP
```

## Repository structure

| Directory | Purpose |
|---|---|
| [scripts/](scripts/) | Training, evaluation and plotting scripts |
| [data/](data/) | Source dataset used by the R pipeline |
| [models/](models/) | Saved random forest, elastic net and LightGBM models |
| [results/](results/) | Training cross-validation and hold-out leaderboards |
| [figures/](figures/) | Benchmark chart, SHAP summary and original report comparison |

## Run the analysis

### Requirements

- R 4.x
- The R packages listed at the top of `scripts/ML_design.R` and `scripts/SHAP.R`

From the repository root:

```bash
Rscript scripts/ML_design.R
Rscript scripts/SHAP.R
Rscript scripts/plot_benchmark.R
```

The scripts install missing R packages automatically. LightGBM installation
can require a working C/C++ toolchain on some systems.

`scripts/plot_benchmark.R` uses base R and can regenerate the benchmark chart
directly from the included leaderboard. `scripts/performance.R` generates
the original report comparison, which includes the separately reported TabNet
result. `scripts/performance_compare.R` uses objects from the training script
and must be sourced in the same R session after `scripts/ML_design.R`.

## Data source

Rabie El Kharoua (2024), *Alzheimer’s Disease Dataset*, Kaggle:

- Dataset page: <https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset>
- Dataset DOI: <https://doi.org/10.34740/KAGGLE/DSV/8668279>

The dataset contains 2,149 de-identified records with demographic, lifestyle,
clinical, cognitive, functional, and behavioural variables.

## Interpretation and limitations

- MMSE and ADL are prominent predictors in the included interpretability
  outputs, but model importance does not establish causality.
- Results come from a single public, cross-sectional dataset.
- No external or multi-centre validation is included.
- Threshold-dependent sensitivity and specificity must be selected for a
  predefined use case rather than chosen after inspecting test outcomes.
- The repository is an educational benchmark and not a clinical device.

## Attribution

Machine-learning modelling, analysis, and visualisation in this repository were
developed by Hongyao Yang as part of BIO215 at Xi’an
Jiaotong-Liverpool University.

The original report credits the wider group for the web application, R package,
writing, and discussion contributions. The report itself is not included here
because its cover contains student identifiers.
