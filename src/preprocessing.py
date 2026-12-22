"""Step 2. Run python src/preprocessing.py after python src/feature_selection.py.

This script reads the selected raw columns and the saved row splits.
It fits only the training inputs and never chooses features or trains a predictor.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Always find the project folder from the location of this script.
ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports" / "preprocessing"
SELECTED = ROOT / "data" / "selected"
OUTPUT = ROOT / "data" / "preprocessed"
TRANSFORMERS = ROOT / "preprocessors"
TARGETS = ["loan_grade", "loan_int_rate", "loan_status"]


def make_preprocessor(numeric, categorical):
    # Learn all replacement values, scales and categories from X_train only.
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ], verbose_feature_names_out=False)


def preprocess_target(target):
    folder = SELECTED / target
    schema = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    numeric, categorical = schema["numeric"], schema["categorical"]
    columns = numeric + categorical
    if schema["target"] != target or not columns or len(columns) != len(set(columns)):
        raise ValueError(f"Check the selected columns for {target}.")
    if set(columns).intersection(TARGETS + ["client_ID"]):
        raise ValueError("A target or client ID was included as an input.")

    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    for part in [train, test]:
        if list(part.columns) != columns + [target] or part[target].isna().any():
            raise ValueError(f"Input files do not match the selection for {target}. Run Step 1 again.")
    if train[columns].isna().all().any():
        raise ValueError(f"An input for {target} has no observed training values.")

    processor = make_preprocessor(numeric, categorical)
    processor.fit(train[columns])
    names = processor.get_feature_names_out()
    out = OUTPUT / target
    out.mkdir(parents=True, exist_ok=True)

    for name, part in [("train", train), ("test", test)]:
        # Both sets use the same fitted transformer. Keep y in its original units.
        matrix = processor.transform(part[columns])
        if not np.isfinite(matrix).all():
            raise ValueError(f"Invalid values remain in {target} / {name}.")
        pd.DataFrame(matrix, columns=names).to_csv(out / f"X_{name}.csv", index=False)
        part[[target]].to_csv(out / f"y_{name}.csv", index=False)

    TRANSFORMERS.mkdir(exist_ok=True)
    joblib.dump(processor, TRANSFORMERS / f"{target}_preprocessor.joblib")
    return {
        "target": target, "train_rows": len(train), "test_rows": len(test),
        "selected_inputs": len(columns), "encoded_columns": len(names),
        "missing_train_before": train[columns].isna().sum().sum(),
        "missing_test_before": test[columns].isna().sum().sum(),
        "missing_after": 0,
    }


def main():
    for target in TARGETS:
        for name in ["features.json", "train.csv", "test.csv"]:
            if not (SELECTED / target / name).is_file():
                raise FileNotFoundError("Run python src/feature_selection.py from the main project folder first.")
    summary = pd.DataFrame([preprocess_target(target) for target in TARGETS])
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Preprocessing complete. See data/preprocessed/ and preprocessors/.")


if __name__ == "__main__":
    main()
