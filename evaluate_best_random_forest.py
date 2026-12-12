
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

print("Loading datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

# Original Random Forest
print("\nTraining original Random Forest...")

baseline = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

# Best Optuna configuration: Trial 14
print("\nTraining optimized Random Forest...")

optimized = RandomForestClassifier(
    n_estimators=450,
    max_depth=None,
    min_samples_split=8,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

optimized.fit(X_train, y_train)
optimized_pred = optimized.predict(X_test)

# Evaluate both models
results = {
    "Original Random Forest": {
        "Accuracy": accuracy_score(y_test, baseline_pred),
        "Macro F1": f1_score(y_test, baseline_pred, average="macro"),
        "Weighted F1": f1_score(y_test, baseline_pred, average="weighted")
    },
    "Optuna Tuned Random Forest": {
        "Accuracy": accuracy_score(y_test, optimized_pred),
        "Macro F1": f1_score(y_test, optimized_pred, average="macro"),
        "Weighted F1": f1_score(y_test, optimized_pred, average="weighted")
    }
}

print("\n========== FINAL TEST RESULTS ==========")

for model_name, metrics in results.items():
    print(f"\n{model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, optimized_pred))

# Save model and results
joblib.dump(optimized, MODEL_DIR / "rf_optuna_model.pkl")

pd.DataFrame(results).T.to_csv(
    RESULT_DIR / "rf_optuna_final_comparison.csv"
)

with open(RESULT_DIR / "rf_optuna_final_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nModel and evaluation results saved successfully.")
