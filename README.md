# Engine Predictive Maintenance – MLOps Pipeline

Unexpected engine failures cause costly repairs, downtime and safety risks. This repository holds an
end-to-end MLOps pipeline that predicts, from six engine sensor readings, whether an engine needs
maintenance. It registers the data, prepares it, tunes and tracks three models, chooses the alert
threshold from the business cost of missed faults against inspections, commits the best model back
to the repository and serves it through a Streamlit app.

## Repository structure

```
.github/workflows/pipeline.yml            # CI/CD: register -> prepare -> train + threshold -> commit model
requirements.txt                          # pipeline dependencies (GitHub Actions)
predictive_maintenance/
├── data/engine_data.csv                  # registered dataset (19,535 engines, 6 sensors)
├── model_building/
│   ├── data_register.py                  # checks the expected columns and the target, prints a summary
│   ├── prep.py                           # cleaning + stratified 80/20 train/test split
│   ├── train.py                          # Decision Tree, Random Forest, XGBoost; GridSearchCV on ROC-AUC + MLflow
│   └── threshold.py                      # cost-based alert threshold from out-of-fold predictions
└── deployment/
    ├── app.py                            # Streamlit app
    ├── requirements.txt                  # app dependencies (Streamlit Community Cloud)
    ├── best_predictive_maintenance_model_v1.joblib   # committed by the pipeline
    ├── best_model_metrics.json           # thresholds, best parameters, metrics
    ├── model_comparison.csv              # cross-validated and test scores of every model
    ├── threshold_costs.csv               # cost, recall and precision at every threshold
    └── threshold_sensitivity.csv         # best threshold for different cost ratios
```

## Pipeline

Every push to `main` runs three chained jobs in GitHub Actions:

1. **register-data** – validates `engine_data.csv` (expected columns, 0/1 target).
2. **prepare-data** – cleans the data, makes a stratified 80/20 split and uploads it as the
   `train-test-split` workflow artifact.
3. **train-model** – downloads the split, tunes the models with 5-fold GridSearchCV on ROC-AUC while
   logging every combination to MLflow, chooses the alert threshold with the lowest expected cost,
   smoke-tests the saved model, uploads the MLflow runs and commits the model files to
   `predictive_maintenance/deployment/` with `[skip ci]`.

The cost assumptions can be changed with the `INSPECTION_COST` and `BREAKDOWN_COST` environment
variables in `threshold.py`.

## App

`predictive_maintenance/deployment/app.py` runs on Streamlit Community Cloud (Python 3.12) and loads the
committed model directly from this repository. It scores one engine from manual inputs or a CSV of
engines, sorted by risk.
