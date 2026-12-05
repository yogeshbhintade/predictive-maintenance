# Data registration: check that the predictive maintenance dataset is in the repo and looks
# the way we expect, then print a quick summary of it.
import sys
import pandas as pd

DATASET_PATH = "predictive_maintenance/data/engine_data.csv"

EXPECTED_COLUMNS = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp", "Engine Condition"]

# Read the dataset straight from the repo's data folder
df = pd.read_csv(DATASET_PATH)
print(f"Loaded {DATASET_PATH}")

# Is any expected column missing? If so, stop here so the pipeline
# doesn't go on to train a model on broken data.
missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
if missing_cols:
    print(f"Validation failed - missing columns: {missing_cols}")
    sys.exit(1)

# The target should only ever be 0 (Normal) or 1 (Faulty)
if not df["Engine Condition"].isin([0, 1]).all():
    print("Validation failed - Engine Condition must contain only 0 and 1")
    sys.exit(1)

# Everything looks good, so print a short summary of the data
print("Validation passed - all expected columns are present")
print(f"Rows and columns : {df.shape}")
print(f"Missing values   : {df.isna().sum().sum()}")
print(f"Duplicate rows   : {df.duplicated().sum()}")
print("\nEngine Condition (0 = Normal, 1 = Faulty):")
print(df["Engine Condition"].value_counts().to_string())
print("\nDataset registered successfully.")
