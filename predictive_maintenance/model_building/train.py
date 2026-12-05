# Model training: tune Decision Tree, Random Forest and XGBoost models, record
# every experiment in MLflow, pick the best one, and save it for the Streamlit app.
import json
import os

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

# In GitHub Actions the workflow starts an MLflow server and tells us its
# address; when we run this by hand, the runs are saved in a local mlruns folder
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
mlflow.set_experiment("engine-predictive-maintenance")

# Load the training and test sets that prep.py created
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv")["engine_condition"]
ytest = pd.read_csv("ytest.csv")["engine_condition"]

# All six sensor columns are numeric, and tree models don't need scaling,
# so the raw readings go straight into the models without any preprocessing.
# Each candidate comes with the settings we want to try; grid search tests every combination.
candidates = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=42),
        {
            "max_depth": [3, 5, 7, 10],           # how deep the tree can grow
            "min_samples_leaf": [1, 10, 30, 50],  # smallest group of engines allowed in a leaf
            "criterion": ["gini", "entropy"],     # how the tree measures a good split
        },
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200],           # number of trees
            "max_depth": [6, 10, None],           # how deep each tree can grow (None = no limit)
            "min_samples_leaf": [5, 20],          # smallest group of engines allowed in a leaf
            "max_features": ["sqrt", None],       # how many sensors each split can look at
        },
    ),
    "XGBoost": (
        xgb.XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1, tree_method="hist"),
        {
            "n_estimators": [100, 200],           # number of trees
            "max_depth": [3, 5, 7],               # how deep each tree can grow
            "learning_rate": [0.05, 0.1],         # how big a step each tree takes
            "colsample_bytree": [0.6, 0.8],       # share of sensors each tree sees
            "subsample": [0.8, 1.0],              # share of rows each tree sees
            "reg_lambda": [1, 5],                 # penalty that keeps trees simple
        },
    ),
}

# Models are tuned and chosen on ROC-AUC, which does not depend on a cut-off.
# THRESHOLD is only used to report accuracy, precision, recall and F1; 0.50 is the
# default, and the threshold table in the notebook shows the trade-off for other values
THRESHOLD = 0.50


def score(model, X, y):
    """Measure how well a model predicts faulty engines in a dataset."""
    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted),  # of engines we flag, how many are faulty
        "recall": recall_score(y, predicted),        # of faulty engines, how many we catch
        "f1": f1_score(y, predicted),                # balance of precision and recall
        "roc_auc": roc_auc_score(y, probability),
    }


results = []
best = None  # the winning model so far

for name, (model, param_grid) in candidates.items():
    with mlflow.start_run(run_name=f"{name}-gridsearch") as run:
        # Try every combination, using 5-fold cross-validation, and pick the one
        # with the best ROC-AUC (how well it ranks faulty engines above healthy ones)
        search = GridSearchCV(model, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
        search.fit(Xtrain, ytrain)

        # Record every combination we tried as its own small run in MLflow
        for i, params in enumerate(search.cv_results_["params"]):
            with mlflow.start_run(run_name=f"{name}-combo-{i:02d}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metric("cv_mean_roc_auc", search.cv_results_["mean_test_score"][i])
                mlflow.log_metric("cv_std_roc_auc", search.cv_results_["std_test_score"][i])

        # Score this model's best version on the training data and on the unseen test data
        train_metrics = score(search.best_estimator_, Xtrain, ytrain)
        test_metrics = score(search.best_estimator_, Xtest, ytest)

        # Record the best settings and scores on this model's main run
        mlflow.set_tag("model_family", name)
        mlflow.log_params(search.best_params_)
        mlflow.log_param("threshold", THRESHOLD)
        mlflow.log_metric("cv_best_roc_auc", search.best_score_)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    print(f"{name:<13} CV ROC-AUC={search.best_score_:.4f} | test: "
          + " ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))
    results.append({"model": name, "cv_roc_auc": search.best_score_,
                    **{f"test_{k}": v for k, v in test_metrics.items()},
                    "best_params": json.dumps(search.best_params_, default=str)})

    # Choose the winner by cross-validation ROC-AUC, not test score, so the test set stays unbiased
    if best is None or search.best_score_ > best["cv_roc_auc"]:
        best = {"name": name, "model": search.best_estimator_, "cv_roc_auc": search.best_score_,
                "params": search.best_params_, "train_metrics": train_metrics,
                "test_metrics": test_metrics, "run_id": run.info.run_id}

print(f"\nBest model (by CV ROC-AUC): {best['name']}")

# Save the comparison table, the best model, and a small JSON file with the
# threshold and scores that the app and notebook read
os.makedirs("predictive_maintenance/deployment", exist_ok=True)
pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False).to_csv(
    "predictive_maintenance/deployment/model_comparison.csv", index=False)
joblib.dump(best["model"], "predictive_maintenance/deployment/best_predictive_maintenance_model_v1.joblib")
with open("predictive_maintenance/deployment/best_model_metrics.json", "w") as f:
    json.dump({
        "model": best["name"],
        "classification_threshold": THRESHOLD,
        "cv_roc_auc": round(float(best["cv_roc_auc"]), 4),
        "best_params": best["params"],
        "features": list(Xtrain.columns),
        "train_metrics": {k: round(float(v), 4) for k, v in best["train_metrics"].items()},
        "test_metrics": {k: round(float(v), 4) for k, v in best["test_metrics"].items()},
        "mlflow_run_id": best["run_id"],
    }, f, indent=2)

print("Saved model_comparison.csv, best_predictive_maintenance_model_v1.joblib and best_model_metrics.json "
      "to predictive_maintenance/deployment/")
