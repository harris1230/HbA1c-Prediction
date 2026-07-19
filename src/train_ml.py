# ==========================================================
# HbA1c Prediction using PPG Features
# Part 1 : Data Loading & Patient-wise Train-Test Split
# ==========================================================

import os
import warnings

import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

import time
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# ==========================================================
# Create output folders
# ==========================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_csv("data/features.csv")

print(f"Dataset Shape : {df.shape}")
print()

# ==========================================================
# Basic Information
# ==========================================================

print("=" * 60)
print("Dataset Information")
print("=" * 60)

print(f"Number of Samples   : {len(df)}")
print(f"Number of Features  : {len(df.columns)-3}")
print(f"Unique Patients     : {df['patient_id'].nunique()}")
print(f"Unique Recordings   : {df['recording'].nunique()}")
print()

# ==========================================================
# Missing Values
# ==========================================================

missing = df.isnull().sum().sum()

print("=" * 60)
print("Missing Value Check")
print("=" * 60)

print(f"Total Missing Values : {missing}")

if missing != 0:
    print("\nMissing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

print()

# ==========================================================
# Duplicate Rows
# ==========================================================

duplicates = df.duplicated().sum()

print("=" * 60)
print("Duplicate Check")
print("=" * 60)

print(f"Duplicate Rows : {duplicates}")

if duplicates > 0:
    print("Removing duplicate rows...")
    df = df.drop_duplicates()
    print(f"New Shape : {df.shape}")

print()

# ==========================================================
# Handle Missing Values
# ==========================================================

print("=" * 60)
print("Handling Missing Values")
print("=" * 60)

# Replace infinities with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill missing feature values with the column median
df.fillna(df.median(numeric_only=True), inplace=True)

print("Missing Values After Cleaning :", df.isnull().sum().sum())
print()

# ==========================================================
# Feature & Target Separation
# ==========================================================

feature_columns = [
    col
    for col in df.columns
    if col not in ["HbA1c", "patient_id", "recording"]
]

X = df[feature_columns]

y = df["HbA1c"]

groups = df["patient_id"]

print("=" * 60)
print("Feature Matrix")
print("=" * 60)

print(f"X Shape : {X.shape}")
print(f"y Shape : {y.shape}")

print()


# ==========================================================
# Patient-wise Train/Test Split
# ==========================================================

print("=" * 60)
print("Creating Patient-wise Train/Test Split")
print("=" * 60)

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

print()
print(f"Training Patients : {train_groups.nunique()}")
print(f"Testing Patients  : {test_groups.nunique()}")

# Safety Check
common = set(train_groups.unique()) & set(test_groups.unique())

print()

if len(common) == 0:
    print("✓ Patient leakage check passed.")
else:
    print("✗ Data leakage detected!")

print()

print("=" * 60)
print("Part 1 Completed Successfully")
print("=" * 60)

# ==========================================================
# Model Training
# ==========================================================

print("=" * 60)
print("Training Models")
print("=" * 60)

models = {

    "Linear Regression":
        LinearRegression(),

    "Decision Tree":
        DecisionTreeRegressor(
            max_depth=15,
            random_state=42
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ),

    "CatBoost":
        CatBoostRegressor(
            iterations=200,
            learning_rate=0.1,
            depth=6,
            verbose=0,
            random_seed=42
        )
}

results = []

best_model = None
best_model_name = ""
best_r2 = -999

predictions_df = pd.DataFrame({
    "Actual": y_test.values
})

for name, model in models.items():

    print(f"\nTraining {name}...")

    start = time.time()

    model.fit(X_train, y_train)

    end = time.time()

    train_time = end - start

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    predictions_df[name] = predictions

    results.append({
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "Training Time (sec)": round(train_time, 2)
    })

    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²  : {r2:.4f}")
    print(f"Time: {train_time:.2f} sec")

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = name

        # ==========================================================
# Results
# ==========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2",
    ascending=False
)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

predictions_df.to_csv(
    "results/predictions.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\n")
print("=" * 70)
print(f"Best Model : {best_model_name}")
print(f"Best R²    : {best_r2:.4f}")
print("=" * 70)