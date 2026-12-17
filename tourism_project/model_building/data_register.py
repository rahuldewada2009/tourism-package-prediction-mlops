"""
Data registration for the Wellness Tourism project.

Reads the dataset that lives in the repository (tourism_project/data/tourism.csv),
validates it against the expected schema, prints a summary and writes a small
registration record. Exits with code 1 if validation fails so the CI pipeline stops.
"""
import hashlib
import json
import os
import sys

import pandas as pd

DATA_PATH = os.getenv("DATA_PATH", "tourism_project/data/tourism.csv")
REGISTRY_PATH = os.getenv("REGISTRY_PATH", "tourism_project/data/dataset_registry.json")
TARGET = "ProdTaken"

# Columns listed in the project's data dictionary
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def md5_of_file(path):
    """Checksum used to detect any change to the registered data."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    print("=" * 70)
    print("DATA REGISTRATION :", DATA_PATH)
    print("=" * 70)

    # 1. File exists and is readable
    if not os.path.isfile(DATA_PATH):
        print(f"[FAIL] Dataset not found at {DATA_PATH}")
        sys.exit(1)
    df = pd.read_csv(DATA_PATH)

    errors = []
    # 2. Schema checks
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")
    # 3. Content checks
    if df.empty:
        errors.append("Dataset is empty")
    if TARGET in df.columns and not set(df[TARGET].dropna().unique()).issubset({0, 1}):
        errors.append(f"Target {TARGET} must only contain 0/1")
    if "CustomerID" in df.columns and df["CustomerID"].duplicated().any():
        errors.append("CustomerID values are not unique")

    print(f"[{'OK' if not missing_cols else 'FAIL'}] Expected columns present: "
          f"{len(EXPECTED_COLUMNS) - len(missing_cols)}/{len(EXPECTED_COLUMNS)}")
    if extra_cols:
        print(f"[INFO] Extra columns found (will be dropped during preparation): {extra_cols}")

    # 4. Summary
    print(f"\nRows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"Total missing values: {int(df.isna().sum().sum())}")
    print(f"Fully duplicated rows: {int(df.duplicated().sum())}")
    if TARGET in df.columns:
        dist = df[TARGET].value_counts().sort_index()
        print("\nTarget distribution (ProdTaken):")
        for label, count in dist.items():
            print(f"  {label}: {count:>5} ({count / len(df):.1%})")
    print("\nColumn dtypes:")
    print(df.dtypes.to_string())

    if errors:
        print("\nVALIDATION FAILED:")
        for err in errors:
            print("  -", err)
        sys.exit(1)

    # 5. Registration record (deterministic: same data -> same file)
    record = {
        "dataset_name": "tourism",
        "path": DATA_PATH,
        "md5": md5_of_file(DATA_PATH),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "target": TARGET,
        "schema": {c: str(t) for c, t in df.dtypes.items()},
    }
    with open(REGISTRY_PATH, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(f"\n[OK] Dataset validated and registered -> {REGISTRY_PATH} (md5 {record['md5']})")


if __name__ == "__main__":
    main()
