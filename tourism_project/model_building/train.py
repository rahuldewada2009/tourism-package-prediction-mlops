"""
Model training with hyperparameter tuning and MLflow experiment tracking.

Loads the train/test splits produced by prep.py (downloaded from the 'data-splits'
workflow artifact), tunes an XGBoost pipeline with GridSearchCV, logs every tuned
parameter combination to MLflow, evaluates the best model on the test set and saves
it to tourism_project/deployment/ so the workflow can commit it to the repository.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SPLIT_DIR = os.getenv("SPLIT_DIR", ".")
MODEL_DIR = os.getenv("MODEL_DIR", "tourism_project/deployment")
MODEL_FILE = "best_tourism_model.joblib"
CONFIG_FILE = "model_config.json"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "tourism-package-prediction")
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation",
]

# Hyperparameter search space (2 x 3 x 2 x 2 x 2 = 48 combinations)
PARAM_GRID = {
    "xgbclassifier__n_estimators": [150, 300],
    "xgbclassifier__max_depth": [4, 6, 8],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__subsample": [0.8, 1.0],
    "xgbclassifier__colsample_bytree": [0.7, 1.0],
}
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc"}


def short(name):
    """'xgbclassifier__max_depth' -> 'max_depth'"""
    return name.split("__", 1)[-1]


def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def main():
    # 1. Load the splits (from the workflow artifact / local prep step)
    Xtrain = pd.read_csv(os.path.join(SPLIT_DIR, "Xtrain.csv"))
    Xtest = pd.read_csv(os.path.join(SPLIT_DIR, "Xtest.csv"))
    ytrain = pd.read_csv(os.path.join(SPLIT_DIR, "ytrain.csv")).squeeze("columns")
    ytest = pd.read_csv(os.path.join(SPLIT_DIR, "ytest.csv")).squeeze("columns")
    print(f"Train {Xtrain.shape} | Test {Xtest.shape}")

    # 2. Define the model pipeline
    preprocessor = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_FEATURES),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL_FEATURES),
    )
    scale_pos_weight = float((ytrain == 0).sum() / (ytrain == 1).sum())
    model = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                              tree_method="hist", random_state=RANDOM_STATE, n_jobs=1)
    pipeline = make_pipeline(preprocessor, model)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(pipeline, PARAM_GRID, scoring=SCORING, refit="f1", cv=cv, n_jobs=-1)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    print("MLflow tracking URI:", TRACKING_URI, "| experiment:", EXPERIMENT)

    run_name = "xgb-gridsearch-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"stage": "training", "model_family": "XGBoost",
                         "triggered_by": "github-actions" if os.getenv("GITHUB_ACTIONS") == "true" else "local"})
        mlflow.log_params({"cv_folds": 5, "refit_metric": "f1",
                           "grid_size": int(np.prod([len(v) for v in PARAM_GRID.values()])),
                           "scale_pos_weight": round(scale_pos_weight, 4),
                           "n_train": len(Xtrain), "n_test": len(Xtest)})

        # 3. Tune
        grid.fit(Xtrain, ytrain)

        # 4. Log every tuned parameter combination as a nested run
        res = grid.cv_results_
        for i, params in enumerate(res["params"]):
            with mlflow.start_run(run_name=f"candidate-{i:02d}", nested=True):
                mlflow.log_params({short(k): v for k, v in params.items()})
                metrics = {f"cv_mean_{m}": float(res[f"mean_test_{m}"][i]) for m in SCORING}
                metrics.update({f"cv_std_{m}": float(res[f"std_test_{m}"][i]) for m in SCORING})
                mlflow.log_metrics(metrics)
                mlflow.set_tag("rank_by_f1", int(res["rank_test_f1"][i]))

        best_model = grid.best_estimator_
        best_params = {short(k): v for k, v in grid.best_params_.items()}
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_f1", float(grid.best_score_))
        print("Best parameters:", best_params)
        print(f"Best CV F1: {grid.best_score_:.4f}")

        # 5. Decision threshold from out-of-fold predictions on the TRAINING set only
        oof = cross_val_predict(best_model, Xtrain, ytrain, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thresholds = np.round(np.arange(0.20, 0.81, 0.01), 2)
        f1s = [f1_score(ytrain, (oof >= t).astype(int)) for t in thresholds]
        threshold = float(thresholds[int(np.argmax(f1s))])
        mlflow.log_param("decision_threshold", threshold)
        print(f"Decision threshold (max out-of-fold F1): {threshold:.2f}")

        # 6. Evaluate on train and test
        train_metrics = evaluate(ytrain, best_model.predict_proba(Xtrain)[:, 1], threshold)
        test_proba = best_model.predict_proba(Xtest)[:, 1]
        test_metrics = evaluate(ytest, test_proba, threshold)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        test_pred = (test_proba >= threshold).astype(int)
        report = classification_report(ytest, test_pred, target_names=["Not purchased", "Purchased"])
        mlflow.log_text(report, "classification_report_test.txt")

        cm = confusion_matrix(ytest, test_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"]); ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title("Confusion matrix (test)")
        mlflow.log_figure(fig, "confusion_matrix_test.png")
        plt.close(fig)

        feat_names = best_model[0].get_feature_names_out()
        importances = pd.Series(best_model[-1].feature_importances_, index=feat_names).sort_values(ascending=False)
        mlflow.log_text(importances.to_csv(header=["importance"]), "feature_importances.csv")

        print("\nTrain metrics:", {k: round(v, 4) for k, v in train_metrics.items()})
        print("Test metrics :", {k: round(v, 4) for k, v in test_metrics.items()})
        print("\nClassification report (test):\n" + report)

        # 7. Save the best model (+ its config) where the workflow will commit it
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_path = f"{MODEL_DIR}/{MODEL_FILE}"
        joblib.dump(best_model, model_path)
        config = {
            "model_file": MODEL_FILE,
            "decision_threshold": threshold,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "best_params": best_params,
            "cv_best_f1": round(float(grid.best_score_), 4),
            "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
            "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgb.__version__,
                                 "pandas": pd.__version__, "numpy": np.__version__},
            "mlflow_run_id": parent.info.run_id,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(os.path.join(MODEL_DIR, CONFIG_FILE), "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)
        mlflow.log_artifact(model_path, artifact_path="model")
        mlflow.log_artifact(os.path.join(MODEL_DIR, CONFIG_FILE), artifact_path="model")
        print(f"Saved best model -> {model_path}")
        print(f"MLflow parent run id: {parent.info.run_id} ({len(res['params'])} nested candidate runs)")


if __name__ == "__main__":
    main()
