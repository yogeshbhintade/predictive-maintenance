# Data preparation: clean the engine sensor dataset and split it into training
# and test sets that the model-training step can use.
import pandas as pd
from sklearn.model_selection import train_test_split

# Read the dataset from the repo's data folder
df = pd.read_csv("predictive_maintenance/data/engine_data.csv")
print(f"Loaded dataset: {df.shape}")
rows_loaded = len(df)

# Rename columns to consistent snake_case names
rename_map = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}
df = df.rename(columns=rename_map)

# Keep only the expected sensor and target columns; drop anything else (IDs, export leftovers)
expected_columns = [column for column in rename_map.values() if column in df.columns]
extra_columns = [column for column in df.columns if column not in expected_columns]
df = df[expected_columns]

# Drop columns that have a single value; they carry no information for the model
constant_columns = [column for column in df.columns if df[column].nunique() <= 1]
df = df.drop(columns=constant_columns)
print(f"Dropped columns: {extra_columns + constant_columns or 'none'}")

# Remove rows with missing values and exact duplicate rows
before = len(df)
df = df.dropna().drop_duplicates()
print(f"Removed {before - len(df)} missing or duplicate rows")

# Remove physically impossible readings: rpm must be above 0 and no sensor can be negative
features = [column for column in df.columns if column != "engine_condition"]
before = len(df)
df = df[(df["engine_rpm"] > 0) & (df[features] >= 0).all(axis=1)]
print(f"Removed {before - len(df)} rows with impossible sensor values")
print(f"Rows: {rows_loaded:,} -> {len(df):,} after cleaning")

# Separate the sensor readings (X) from what we want to predict (y)
X = df.drop(columns=["engine_condition"])
y = df["engine_condition"].astype(int)

# Keep 80% of the rows for training and 20% for testing. stratify=y keeps the
# share of faulty engines the same in both sets.
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save the four files; the GitHub workflow hands them to the training job
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"Training set: {Xtrain.shape}, faulty engines {ytrain.mean():.1%}")
print(f"Test set    : {Xtest.shape}, faulty engines {ytest.mean():.1%}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv and ytest.csv")
