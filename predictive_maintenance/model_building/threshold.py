# Alert threshold: choose the probability cut-off that gives the lowest maintenance cost.
# The threshold is chosen on out-of-fold predictions for the training set, so the test set
# is only used to report how the chosen threshold performs on unseen engines.
import json
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

DEPLOY_DIR = "predictive_maintenance/deployment"
MODEL_PATH = f"{DEPLOY_DIR}/best_predictive_maintenance_model_v1.joblib"
METRICS_PATH = f"{DEPLOY_DIR}/best_model_metrics.json"

# Business cost assumptions, in relative units (1 = the cost of one planned inspection).
# A flagged engine costs one inspection; a faulty engine that is missed breaks down in
# service and costs BREAKDOWN_COST. Replace these with real figures from the business,
# either here or with environment variables in the workflow.
INSPECTION_COST = float(os.getenv("INSPECTION_COST", "1.0"))
BREAKDOWN_COST = float(os.getenv("BREAKDOWN_COST", "2.0"))
COST_RATIOS = [1.0, 1.5, 2.0, 3.0, 5.0]       # breakdown cost / inspection cost, for the sensitivity table
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
TOP_SHARE = 0.10                              # the riskiest 10% of engines are marked "inspect first"

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
mlflow.set_experiment("engine-predictive-maintenance")

Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv")["engine_condition"].to_numpy()
ytest = pd.read_csv("ytest.csv")["engine_condition"].to_numpy()

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH) as f:
    meta = json.load(f)

# Out-of-fold probabilities: each training engine is scored by a copy of the best model
# that did not see it during fitting, so the cost curve is not optimistic
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(clone(model), Xtrain, ytrain, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
print(f"Out-of-fold ROC-AUC on the training set: {roc_auc_score(ytrain, oof):.4f}")


def cost_table(prob, y, inspection_cost, breakdown_cost):
    """Flag rate, recall, precision and cost per engine for every threshold."""
    rows = []
    for t in THRESHOLDS:
        flagged = prob >= t
        caught = (flagged & (y == 1)).sum()
        missed = (~flagged & (y == 1)).sum()
        rows.append({
            "threshold": t,
            "flagged_share": flagged.mean(),
            "recall": caught / (y == 1).sum(),
            "precision": caught / flagged.sum() if flagged.any() else np.nan,
            "cost_per_engine": (flagged.sum() * inspection_cost + missed * breakdown_cost) / len(y),
        })
    return pd.DataFrame(rows)


def simple_policies(y, inspection_cost, breakdown_cost):
    """Cost per engine of the two policies that need no model."""
    return {"inspect_all": inspection_cost, "inspect_none": y.mean() * breakdown_cost}


# 1) Cost curve for the chosen cost assumptions, and the cheapest threshold
costs = cost_table(oof, ytrain, INSPECTION_COST, BREAKDOWN_COST)
best_row = costs.loc[costs["cost_per_engine"].idxmin()]
alert_threshold = float(best_row["threshold"])
simple = simple_policies(ytrain, INSPECTION_COST, BREAKDOWN_COST)
best_simple = min(simple.values())
saving = 1 - best_row["cost_per_engine"] / best_simple

print(f"\nCost assumptions: inspection = {INSPECTION_COST}, breakdown = {BREAKDOWN_COST} "
      f"(ratio {BREAKDOWN_COST / INSPECTION_COST:.1f})")
print(f"Cheapest threshold: {alert_threshold:.2f} -> cost per engine {best_row['cost_per_engine']:.3f} "
      f"(inspect all {simple['inspect_all']:.3f}, inspect none {simple['inspect_none']:.3f}, "
      f"saving vs best simple policy {saving:.1%})")

# 2) Sensitivity: how the best threshold moves when breakdowns cost more or less
sensitivity = []
for ratio in COST_RATIOS:
    table = cost_table(oof, ytrain, 1.0, ratio)
    row = table.loc[table["cost_per_engine"].idxmin()]
    policies = simple_policies(ytrain, 1.0, ratio)
    sensitivity.append({
        "cost_ratio": ratio,
        "best_threshold": row["threshold"],
        "model_cost": row["cost_per_engine"],
        "inspect_all_cost": policies["inspect_all"],
        "inspect_none_cost": policies["inspect_none"],
        "saving_vs_best_simple": 1 - row["cost_per_engine"] / min(policies.values()),
        "flagged_share": row["flagged_share"],
        "recall": row["recall"],
    })
sensitivity = pd.DataFrame(sensitivity)
print("\nSensitivity to the cost ratio (out-of-fold, training set):")
print(sensitivity.round(3).to_string(index=False))

# 3) How the chosen threshold performs on the unseen test set
test_prob = model.predict_proba(Xtest)[:, 1]
test_pred = (test_prob >= alert_threshold).astype(int)
test_metrics = {
    "accuracy": accuracy_score(ytest, test_pred),
    "precision": precision_score(ytest, test_pred, zero_division=0),
    "recall": recall_score(ytest, test_pred),
    "f1": f1_score(ytest, test_pred),
    "flagged_share": test_pred.mean(),
    "cost_per_engine": (test_pred.sum() * INSPECTION_COST
                        + ((test_pred == 0) & (ytest == 1)).sum() * BREAKDOWN_COST) / len(ytest),
}
print(f"\nTest set at threshold {alert_threshold:.2f}: "
      + " ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))

# Probability above which an engine is in the riskiest 10% (used for "inspect first")
high_priority_cutoff = float(np.quantile(oof, 1 - TOP_SHARE))
print(f"High-priority cut-off (top {TOP_SHARE:.0%} of risk scores): {high_priority_cutoff:.3f}")

# 4) Record the decision in MLflow and in the files the app reads
with mlflow.start_run(run_name="alert-threshold"):
    mlflow.log_params({"inspection_cost": INSPECTION_COST, "breakdown_cost": BREAKDOWN_COST,
                       "threshold_source": "out-of-fold training predictions"})
    mlflow.log_metric("alert_threshold", alert_threshold)
    mlflow.log_metric("oof_roc_auc", roc_auc_score(ytrain, oof))
    mlflow.log_metric("saving_vs_best_simple_policy", saving)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

costs.to_csv(f"{DEPLOY_DIR}/threshold_costs.csv", index=False)
sensitivity.to_csv(f"{DEPLOY_DIR}/threshold_sensitivity.csv", index=False)
meta.update({
    "alert_threshold": alert_threshold,
    "high_priority_cutoff": round(high_priority_cutoff, 4),
    "cost_assumptions": {"inspection_cost": INSPECTION_COST, "breakdown_cost": BREAKDOWN_COST},
    "oof_roc_auc": round(float(roc_auc_score(ytrain, oof)), 4),
    "alert_test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
})
with open(METRICS_PATH, "w") as f:
    json.dump(meta, f, indent=2)
print("\nSaved alert_threshold to best_model_metrics.json, threshold_costs.csv and threshold_sensitivity.csv")
