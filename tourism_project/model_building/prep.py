"""
Data preparation for the Wellness Tourism project.

Loads the registered dataset from the repository data folder, cleans it, removes
unnecessary columns, performs a stratified train/test split and saves the splits
locally (Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv). In GitHub Actions these
files are uploaded as the 'data-splits' artifact for the training job.
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.getenv("DATA_PATH", "tourism_project/data/tourism.csv")  # repository data folder
OUTPUT_DIR = os.getenv("SPLIT_DIR", ".")                                # where the splits are written
TARGET = "ProdTaken"
TEST_SIZE = 0.20
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation",
]


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH}: {df.shape[0]} rows x {df.shape[1]} columns")

    # 1. Remove unnecessary columns: index artefacts and the customer identifier
    drop_cols = [c for c in df.columns if c.startswith("Unnamed")] + ["CustomerID"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    print("Dropped columns:", drop_cols)

    # 2. Clean categorical values
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string").str.strip()
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    print("Fixed Gender label 'Fe Male' -> 'Female'")
    # The data dictionary defines MaritalStatus as Single / Married / Divorced, so 'Unmarried' means Single
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
    print("Merged MaritalStatus 'Unmarried' -> 'Single'")

    # 3. Enforce numeric types (invalid entries become NaN and are imputed inside the model pipeline)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Rows without a target cannot be used for training
    before = len(df)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    # 5. Remove duplicate customer profiles (would otherwise leak between train and test)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate/invalid rows -> {len(df)} rows remain")
    print(f"Missing values remaining: {int(df.isna().sum().sum())}")

    # 6. Stratified train/test split
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 7. Save the splits locally
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    Xtrain.to_csv(os.path.join(OUTPUT_DIR, "Xtrain.csv"), index=False)
    Xtest.to_csv(os.path.join(OUTPUT_DIR, "Xtest.csv"), index=False)
    ytrain.to_csv(os.path.join(OUTPUT_DIR, "ytrain.csv"), index=False)
    ytest.to_csv(os.path.join(OUTPUT_DIR, "ytest.csv"), index=False)

    print(f"\nTrain: {Xtrain.shape}  purchase rate {ytrain.mean():.3f}")
    print(f"Test : {Xtest.shape}  purchase rate {ytest.mean():.3f}")
    print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv to", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
