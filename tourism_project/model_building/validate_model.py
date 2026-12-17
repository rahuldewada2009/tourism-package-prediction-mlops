"""
Quality gate run by the pipeline before the trained model is committed.

Checks that the saved model loads, accepts a single app-style input row, returns
valid probabilities, and meets minimum performance thresholds on the test split.
Exits with code 1 on failure, which stops the workflow before 'git push'.
"""
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

SPLIT_DIR = os.getenv("SPLIT_DIR", ".")
MODEL_DIR = os.getenv("MODEL_DIR", "tourism_project/deployment")
MIN_F1 = float(os.getenv("MIN_F1", "0.70"))
MIN_RECALL = float(os.getenv("MIN_RECALL", "0.70"))
MIN_ROC_AUC = float(os.getenv("MIN_ROC_AUC", "0.85"))


def main():
    failures = []
    model = joblib.load(os.path.join(MODEL_DIR, "best_tourism_model.joblib"))
    with open(os.path.join(MODEL_DIR, "model_config.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    threshold = config["decision_threshold"]

    # 1. Schema check with one app-style row (same columns the Streamlit app sends)
    sample = pd.DataFrame([{
        "Age": 35, "CityTier": 1, "DurationOfPitch": 15, "NumberOfPersonVisiting": 3,
        "NumberOfFollowups": 4, "PreferredPropertyStar": 3, "NumberOfTrips": 3, "Passport": 1,
        "PitchSatisfactionScore": 3, "OwnCar": 1, "NumberOfChildrenVisiting": 1,
        "MonthlyIncome": 22000, "TypeofContact": "Self Enquiry", "Occupation": "Salaried",
        "Gender": "Male", "ProductPitched": "Basic", "MaritalStatus": "Single", "Designation": "Executive",
    }])
    p = float(model.predict_proba(sample)[0, 1])
    print(f"[{'OK' if 0.0 <= p <= 1.0 else 'FAIL'}] Single-row prediction works (probability={p:.3f})")
    if not 0.0 <= p <= 1.0:
        failures.append("probability out of range")

    # 2. Performance gate on the held-out test split
    Xtest = pd.read_csv(os.path.join(SPLIT_DIR, "Xtest.csv"))
    ytest = pd.read_csv(os.path.join(SPLIT_DIR, "ytest.csv")).squeeze("columns")
    proba = model.predict_proba(Xtest)[:, 1]
    pred = (proba >= threshold).astype(int)
    checks = {
        "f1": (f1_score(ytest, pred), MIN_F1),
        "recall": (recall_score(ytest, pred), MIN_RECALL),
        "roc_auc": (roc_auc_score(ytest, proba), MIN_ROC_AUC),
    }
    for name, (value, minimum) in checks.items():
        ok = value >= minimum
        print(f"[{'OK' if ok else 'FAIL'}] test {name} = {value:.4f} (minimum {minimum})")
        if not ok:
            failures.append(f"{name} {value:.4f} < {minimum}")

    if failures:
        print("MODEL VALIDATION FAILED:", failures)
        sys.exit(1)
    print("Model validation passed: safe to commit the model.")


if __name__ == "__main__":
    main()
