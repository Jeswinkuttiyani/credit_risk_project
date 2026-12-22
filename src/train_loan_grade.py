"""LoanLens | Which risk grade would this loan receive?

The answer is a letter from A to G. This is called multiclass classification.
Start with main() below. X means inputs like income. y means the actual answer.
Run from Credit_risk after feature selection and preprocessing:
    python src/train_loan_grade.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

import feature_selection as fs
from preprocessing import make_preprocessor

TARGET = "loan_grade"
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "separate" / "loan_grade.csv"
MODEL = ROOT / "models" / "separate" / "loan_grade.joblib"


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
    results = results.sort_values("macro_F1", ascending=False)
    print(results.round(4).to_string(index=False))

    # 4. The first row has the best score.
    winner = results.iloc[0]["model"]
    print("Higher macro F1 is better. Each grade counts equally, even rare grades.")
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
    # Classification predicts a category. Balanced weights help rare classes count more.
    return {
        # Estimate the chance of each possible answer.
        "Logistic Regression": LogisticRegression(max_iter=1500),

        # Combine the predictions of 120 decision trees.
        "Class-weighted Random Forest": RandomForestClassifier(
            n_estimators=120, min_samples_leaf=4, class_weight="balanced_subsample",
            random_state=42, n_jobs=2
        ),

        # Each new tree tries to correct earlier mistakes.
        "Class-weighted Histogram Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=135, learning_rate=0.07,
            max_leaf_nodes=21, l2_regularization=1, early_stopping=False, random_state=42
        ),
    }


def compare_models(train, models):
    # Keep a similar mix of answers in each group. Each group gets one turn as the check group.
    y = train[TARGET].to_numpy()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
    # For each grade, precision asks how often that prediction was right.
    # Recall asks how many loans with that grade we found.
    # Macro F1 averages the seven grades' F1 scores with equal weight.
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision,
        "recall": recall,
        "macro_F1": f1,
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
    train, _ = train_test_split(data, test_size=0.20, random_state=42, stratify=data[TARGET])
    train = train.reset_index(drop=True)

    # Check the inputs and training loans against the files saved in Step 1.
    numbers, categories = select_inputs(train)
    schema = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    if schema != {"target": TARGET, "numeric": numbers, "categorical": categories}:
        raise ValueError("Inputs changed. Rerun feature selection and preprocessing.")
    saved = pd.read_csv(folder / "train.csv")
    pd.testing.assert_frame_equal(saved, train[numbers + categories + [TARGET]], check_dtype=False)
    if not set(train[TARGET]).issubset(set("ABCDEFG")):
        raise ValueError("Check loan grades. Expected letters A to G.")
    return train, numbers, categories


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
