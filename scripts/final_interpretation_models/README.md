# Final interpretation models

These scripts support the final figure, SHAP, and PDP interpretation workflows.
They are distinct from the split-dataset predictive-evaluation scripts.

- `logBCF/`: CatBoost model code used for logBCF.
- `logTF/`: CatBoost model code used for logTF.
- `logSCF/`: full-data RandomForest exploratory interpretation workflow.
- `logRCF/`: full-data LightGBM exploratory interpretation workflow.

The logSCF/logRCF full-data models are used for SHAP/PDP interpretation and
final figure generation. They are not used as independent-test estimates of
generalization performance.

