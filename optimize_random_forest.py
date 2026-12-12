import json
import joblib
import optuna
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

DATABASE = BASE_DIR / "rf_optuna_study.db"
STUDY_NAME = "random_forest_tuning"
TOTAL_TRIALS = 30

# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# 3. BASELINE RANDOM FOREST
# ==========================================

print("\nEvaluating original Random Forest...")

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(X_train, y_train)
baseline_pred = baseline_model.predict(X_test)

baseline_accuracy = accuracy_score(y_test, baseline_pred)
baseline_macro_f1 = f1_score(
    y_test, baseline_pred, average="macro"
)
baseline_weighted_f1 = f1_score(
    y_test, baseline_pred, average="weighted"
)

print("\nBASELINE RESULTS")
print("Accuracy:", baseline_accuracy)
print("Macro F1:", baseline_macro_f1)
print("Weighted F1:", baseline_weighted_f1)

# ==========================================
# 4. CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 5. OPTUNA OBJECTIVE
# ==========================================

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=50
        ),

        "max_depth": trial.suggest_categorical(
            "max_depth", [None, 10, 20, 30, 40, 60]
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 20
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 10
        ),

        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),

        "class_weight": trial.suggest_categorical(
            "class_weight",
            [None, "balanced", "balanced_subsample"]
        ),

        "bootstrap": trial.suggest_categorical(
            "bootstrap", [True, False]
        ),

        "random_state": 42,
        "n_jobs": -1
    }

    model = RandomForestClassifier(**params)

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1
    )

    return scores.mean()

# ==========================================
# 6. CREATE OR RESUME OPTUNA STUDY
# ==========================================

print("\nConnecting to saved Optuna study...")

storage = "sqlite:///" + DATABASE.as_posix()

study = optuna.create_study(
    study_name=STUDY_NAME,
    storage=storage,
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    load_if_exists=True
)

completed_trials = sum(
    trial.state == optuna.trial.TrialState.COMPLETE
    for trial in study.trials
)

remaining_trials = max(
    0, TOTAL_TRIALS - completed_trials
)

print("Completed trials:", completed_trials)
print("Remaining trials:", remaining_trials)

# ==========================================
# 7. RUN OR RESUME OPTIMIZATION
# ==========================================

if remaining_trials > 0:

    print("\nStarting optimization...")

    study.optimize(
        objective,
        n_trials=remaining_trials
    )

else:
    print("\nAll 30 trials are already completed.")

print("\nOPTIMIZATION FINISHED!")

print("Best cross-validation Macro F1:", study.best_value)
print("Best hyperparameters:")
print(study.best_params)

# ==========================================
# 8. SAVE TRIAL RESULTS
# ==========================================

study.trials_dataframe().to_csv(
    RESULT_DIR / "rf_optuna_trials.csv",
    index=False
)

with open(
    RESULT_DIR / "rf_optuna_best_params.json",
    "w"
) as f:
    json.dump(study.best_params, f, indent=4)

# ==========================================
# 9. TRAIN OPTIMIZED RANDOM FOREST
# ==========================================

best_params = study.best_params.copy()
best_params["random_state"] = 42
best_params["n_jobs"] = -1

optimized_model = RandomForestClassifier(**best_params)

print("\nTraining optimized Random Forest...")

optimized_model.fit(X_train, y_train)

# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

optimized_pred = optimized_model.predict(X_test)

optimized_accuracy = accuracy_score(
    y_test, optimized_pred
)

optimized_macro_f1 = f1_score(
    y_test, optimized_pred, average="macro"
)

optimized_weighted_f1 = f1_score(
    y_test, optimized_pred, average="weighted"
)

print("\nOPTIMIZED RANDOM FOREST RESULTS")
print("Accuracy:", optimized_accuracy)
print("Macro F1:", optimized_macro_f1)
print("Weighted F1:", optimized_weighted_f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    optimized_pred,
    zero_division=0
))

# ==========================================
# 11. COMPARE BOTH MODELS
# ==========================================

comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Macro F1", "Weighted F1"],
    "Baseline RF": [
        baseline_accuracy,
        baseline_macro_f1,
        baseline_weighted_f1
    ],
    "Optimized RF": [
        optimized_accuracy,
        optimized_macro_f1,
        optimized_weighted_f1
    ]
})

comparison["Difference"] = (
    comparison["Optimized RF"] -
    comparison["Baseline RF"]
)

print("\nFINAL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    RESULT_DIR / "rf_optuna_comparison.csv",
    index=False
)

# ==========================================
# 12. SAVE OPTIMIZED MODEL
# ==========================================

joblib.dump(
    optimized_model,
    MODEL_DIR / "rf_optuna_model.pkl"
)

print("\nEXPERIMENT COMPLETED!")
print("Results saved in:", RESULT_DIR)
print("Resumable database:", DATABASE)
