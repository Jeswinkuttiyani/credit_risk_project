"""LoanLens | What interest rate would a similar loan have?

The answer is a number. For example, 12.5 means 12.5% interest.
Start with main() below. X means inputs like income. y means the actual answer.
Run from Credit_risk after feature selection and preprocessing:
    python src/train_interest_rate.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

import feature_selection as fs
from preprocessing import make_preprocessor

TARGET = "loan_int_rate"
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "separate" / "loan_int_rate.csv"
MODEL = ROOT / "models" / "separate" / "loan_int_rate.joblib"


def main():
    # 1. Load the training loans. Keep the final 20% for a later test.
    train, numbers, categories = load_training_loans()
    inputs = numbers + categories
    print("Training loans:", len(train))
    print("Inputs:", ", ".join(inputs))

    # 2. Choose three models to compare.
    models = make_models()

    # 3. Give every model the same five rounds of practice and checking.
    results = compare_models(train, models)
    results = results.sort_values("MAE_pp", ascending=True)
    print(results.round(4).to_string(index=False))

    # 4. The first row has the best score.
    winner = results.iloc[0]["model"]
    print("Lower MAE is better. It measures the average error in percentage points.")
    print("Selected model:", winner)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT, index=False)

    # 5. Teach the winner using all training loans, then save it.
    # A pipeline keeps the preparation steps and the trained model together.
    final_model = Pipeline([
        ("preprocessor", make_preprocessor(numbers, categories)),
        ("model", models[winner]),
    ])
    final_model.fit(train[inputs], train[TARGET])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL, compress=3)
    print("Saved model:", MODEL)
    print("Saved scores:", REPORT)


def make_models():
    # Regression predicts a number. We try three ways to estimate the rate.
    return {
        # A simple formula combines the inputs.
        "Linear Regression": LinearRegression(),

        # Many trees make estimates. The forest averages them.
        "Random Forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=5, max_features=0.8,
            random_state=42, n_jobs=2
        ),

        # Each new tree tries to correct earlier mistakes.
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=125, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1, early_stopping=False, random_state=42
        ),
    }


def compare_models(train, models):
    # Split the loans into five groups. Each group gets one turn as the check group.
    y = train[TARGET].to_numpy()
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    predictions = {name: np.empty_like(y) for name in models}

    for round_number, (learn, check) in enumerate(folds.split(train, y), start=1):
        print(f"Round {round_number} of 5", flush=True)
        practice = train.iloc[learn]
        validation = train.iloc[check]

        # Only the four practice groups can influence input selection and scaling.
        numbers, categories = select_inputs(practice)
        inputs = numbers + categories
        prep = make_preprocessor(numbers, categories)
        X_practice = prep.fit_transform(practice[inputs])
        X_check = prep.transform(validation[inputs])

        for name, model in models.items():
            fresh_model = clone(model)  # Start each round with an untrained copy.
            fresh_model.fit(X_practice, y[learn])
            predictions[name][check] = fresh_model.predict(X_check)

    # We now have one prediction for each training loan from each model.
    rows = []
    for name, predicted in predictions.items():
        row = calculate_scores(y, predicted)
        rows.append({"model": name, **row})
    return pd.DataFrame(rows)


def calculate_scores(actual, predicted):
    # If the real rate was 12% and we predicted 10%, we missed by 2 points.
    return {
        "MAE_pp": mean_absolute_error(actual, predicted),
        "RMSE_pp": np.sqrt(mean_squared_error(actual, predicted)),  # Penalizes large misses more.
        "R2": r2_score(actual, predicted),  # Compares with always guessing the mean.
    }


def select_inputs(rows):
    # Reuse Step 1's test. A small p-value suggests a link with the answer.
    candidates = fs.NUMBERS + fs.CATEGORIES
    cutoff = fs.ALPHA / len(candidates)  # Stricter because we test several columns.
    selected = []
    for column in candidates:
        test, measure, effect, p_value = fs.association(rows[column], rows[TARGET], TARGET)
        if p_value <= cutoff:
            selected.append(column)
    if not selected:
        raise ValueError("No input passed feature selection.")
    numbers = [column for column in selected if column in fs.NUMBERS]
    categories = [column for column in selected if column in fs.CATEGORIES]
    return numbers, categories


def load_training_loans():
    # Step 1 saved only selected columns. Repeat its split to recover all
    # possible inputs for the five rounds, using the same random seed (42).
    folder = fs.SELECTED / TARGET
    required = [fs.SOURCE, folder / "features.json", folder / "train.csv"]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Run ETL and src/feature_selection.py first.")
    data = pd.read_csv(fs.SOURCE, dtype={"client_ID": str})
    if data["client_ID"].dropna().duplicated().any():
        raise ValueError("Repeated clients need a split that keeps each client together.")
    data = data.dropna(subset=[TARGET])  # Learn only from loans with known answers.
    train, _ = train_test_split(data, test_size=0.20, random_state=42)
    train = train.reset_index(drop=True)

    # Check the inputs and training loans against the files saved in Step 1.
    numbers, categories = select_inputs(train)
    schema = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    if schema != {"target": TARGET, "numeric": numbers, "categorical": categories}:
        raise ValueError("Inputs changed. Rerun feature selection and preprocessing.")
    saved = pd.read_csv(folder / "train.csv")
    pd.testing.assert_frame_equal(saved, train[numbers + categories + [TARGET]], check_dtype=False)
    train[TARGET] = train[TARGET].astype(float)
    return train, numbers, categories


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
