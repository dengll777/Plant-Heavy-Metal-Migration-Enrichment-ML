# Chapter 2 machine-learning modeling code

This repository contains the public release of the Chapter 2 machine-learning
modeling code. The workflows are organized to separate predictive evaluation
from the final interpretation models used for figures, SHAP, and PDP analyses.

All final workflows are no-leakage workflows: train/test splitting is performed
before preprocessing or model fitting, and preprocessing steps such as encoding,
scaling, and imputation are fitted inside scikit-learn pipelines during
cross-validation or final fitting.

## Repository layout

- `scripts/predictive_evaluation/`: reproduces the split-dataset Train, CV, and
  independent Test metrics reported for predictive generalization.
- `scripts/final_interpretation_models/`: contains the model scripts and SHAP
  preparation code used for final figures and interpretation analyses.
- `scripts/figures/`: figure-generation scripts for the heatmap, observed vs.
  predicted plots, Williams plots, SHAP plots, and PDP plots.
- `results/predictive_evaluation/`: result and prediction workbooks for the
  split-dataset predictive evaluation.
- `results/final_interpretation_models/`: result and prediction workbooks used
  by final interpretation figure scripts.
- `figures/plot_data/`: plot-data workbooks used to reproduce published figure
  panels.
- `shap_inputs_no_leakage/`: prepared model and input objects required to
  reproduce SHAP and PDP analyses.
- `data/`: public data placeholder and documentation.

## Environment

The code was developed with Python 3.11.5. A Python 3.11 environment is
recommended.

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Recommended run order

1. Use the curated files in `results/` and `figures/plot_data/` to reproduce
   the main figure panels and reported result summaries.
2. To retrain predictive models or rerun the full model-selection workflows,
   place the complete dataset at `data/full_dataset.xlsx`.
3. To regenerate SHAP/PDP from scratch, use the complete dataset and run
   `scripts/final_interpretation_models/prepare_shap_inputs_no_leakage.py`, or
   request the prepared inputs from the corresponding author.

## Model roles

logSCF and logRCF intentionally have two model roles:

- Split-dataset models are used for generalization evaluation with Train, CV,
  and independent Test metrics.
- Full-data exploratory interpretation models are used for SHAP/PDP and final
  figure interpretation. They are not independent-test estimates of
  generalization performance.

Final model mapping:

- logBCF final prediction model: CatBoost.
- logTF final prediction model: CatBoost.
- logSCF full-data interpretation model: RandomForest.
- logRCF full-data interpretation model: LightGBM.

In this public release, `shap_inputs_no_leakage/` contains only SHAP importance
summary workbooks. Sample-level prepared inputs and model objects (`.pkl` and
`.joblib`) are not included in the GitHub release. They are required to
regenerate SHAP beeswarm/PDP figures directly and can be recreated from the
complete dataset or requested from the corresponding author.

Only one PDP plot-data example is included in this release. The full PDP plot
data can be regenerated from `scripts/figures/plot_all_pdp_no_leakage.py` and
the prepared `shap_inputs_no_leakage/` objects.

The original full dataset is not included in this public package. The full
dataset is available from the corresponding author upon reasonable request.
