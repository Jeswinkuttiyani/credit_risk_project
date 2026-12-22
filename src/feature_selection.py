"""Step 1. Run from the Credit_risk folder after ETL: python src/feature_selection.py

Split first. Use training rows for all statistical choices. Save selected raw
columns for preprocessing.py. No imputation, scaling, encoding or model fitting.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots even when running from a terminal.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway, spearmanr
from sklearn.model_selection import train_test_split

# Both scripts live in Credit_risk/src. Paths work from any VS Code working directory.
ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "processed" / "Credit_Risk_Cleaned.csv"
SELECTED = ROOT / "data" / "selected"
REPORTS = ROOT / "reports" / "feature_selection"
TARGETS = ["loan_grade", "loan_int_rate", "loan_status"]
CATEGORIES = ["person_home_ownership", "loan_intent", "cb_person_default_on_file",
              "education_level", "employment_type"]
NUMBERS = ["person_age", "person_income", "person_emp_length", "loan_amnt",
           "cb_person_cred_hist_length", "loan_term_months", "loan_to_income_ratio",
           "open_accounts", "credit_utilization_ratio", "past_delinquencies"]
ALPHA = 0.05
CORR_LIMIT = 0.80  # A flag for review, never a blanket deletion rule.
EXCLUDE = {
    "client_ID": "Identifier only.",
    **{name: "Prediction target, excluded from every input set." for name in TARGETS},
    "gender": "Excluded from prediction inputs for this project to reduce fairness concerns.",
    "marital_status": "Excluded from prediction inputs for this project to reduce fairness concerns.",
    "other_debt": "The data dictionary identifies this amount as simulated.",
    "debt_to_income_ratio": "Uses simulated other debt.",
}


def save_correlations(train, target, folder):
    """Review numeric inputs, including the two stored ratios, before filtering."""
    data = train.drop(columns=["client_ID"] + [t for t in TARGETS if t != target])
    data = data.select_dtypes(include="number")
    pairs = []
    for method in ["pearson", "spearman"]:
        corr = data.corr(method=method)
        corr.to_csv(folder / f"{method}.csv")
        for i, first in enumerate(corr.columns):
            for second in corr.columns[i + 1:]:
                r = corr.loc[first, second]
                if abs(r) >= CORR_LIMIT:
                    pairs.append([method, first, second, r])

        fig, ax = plt.subplots(figsize=(13, 11))
        chart = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr)), corr.index)
        ax.set_title(f"{target}  /  {method.title()} correlation  /  {len(train):,} training rows", pad=18)
        for (i, j), value in np.ndenumerate(corr.to_numpy()):
            strong = i != j and abs(value) >= CORR_LIMIT
            ax.text(j, i, f"{value:.3f}" if strong else f"{value:.2f}",
                    ha="center", va="center", color="white" if abs(value) > 0.55 else "#172838",
                    fontsize=9, weight="bold" if strong else "normal")
        fig.colorbar(chart, ax=ax, shrink=0.75)
        fig.tight_layout()
        fig.savefig(folder / f"{method}.png", dpi=150)
        plt.close(fig)

    pd.DataFrame(pairs, columns=["method", "first", "second", "correlation"]).to_csv(
        folder / "strong_pairs.csv", index=False)
    return data["loan_percent_income"].corr(data["loan_to_income_ratio"])


def association(x, y, target):
    """Use observed pairs only. Return the test, effect measure, effect and p-value."""
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if x.nunique() < 2 or y.nunique() < 2:
        return "Insufficient variation", "", np.nan, 1.0

    is_category = x.name in CATEGORIES
    is_rate = target == "loan_int_rate"
    if is_category and not is_rate:
        table = pd.crosstab(x, y)
        chi2, p, _, _ = chi2_contingency(table, correction=False)
        v = np.sqrt(chi2 / (len(x) * (min(table.shape) - 1)))
        return "Chi-square", "Cramer's V", v, p

    if not is_category and is_rate:
        rho, p = spearmanr(x, y)
        return "Spearman", "rho", rho, p

    # For grade/status, compare a number across classes. For rate, compare rates across categories.
    values, groups = (y, x) if is_rate else (x, y)
    samples = [s.to_numpy() for _, s in values.groupby(groups)]
    f, p = f_oneway(*samples)
    k = len(samples)
    eta2 = 1.0 if np.isinf(f) else f * (k - 1) / (f * (k - 1) + len(x) - k)
    return "One-way ANOVA", "eta squared", eta2, p


def choose_features(train, target, folder):
    r = save_correlations(train, target, folder)
    ratio = train.loan_amnt / train.person_income
    if (train.person_income <= 0).any() or not np.allclose(train.loan_to_income_ratio, ratio):
        raise ValueError("Review loan_to_income_ratio against loan amount / income in the training data.")

    # The formulas describe the same concept. Prefer the verifiable unrounded field.
    if not np.isfinite(r) or abs(r) < CORR_LIMIT:
        raise ValueError("The two loan shares no longer show the expected overlap. Review the matrix.")
    mismatches = ((ratio - train.loan_percent_income).abs() > 0.005000001).sum()
    excluded = EXCLUDE.copy()
    excluded["loan_percent_income"] = (
        f"Pearson r={r:.6f} with loan_to_income_ratio. {mismatches} differences beyond rounding. "
        "Prefer the ratio verified from loan amount and annual income."
    )

    candidates = NUMBERS + CATEGORIES
    cutoff = ALPHA / len(candidates)  # Bonferroni adjustment across this target's tests.
    selected, rows = [], []
    for col in train.columns:
        row = {"target": target, "feature": col, "selected": False}
        if col in excluded:
            row["reason"] = excluded[col]
        else:
            test, measure, effect, p = association(train[col], train[target], target)
            keep = bool(np.isfinite(p) and p <= cutoff)
            row.update(test=test, observed_rows=train[col].count(), measure=measure, effect=effect,
                       p_value=p, cutoff=cutoff, selected=keep,
                       reason="Passed the training association screen." if keep
                       else "Did not pass the training association screen.")
            if keep:
                selected.append(col)
        rows.append(row)
    if not selected:
        raise ValueError(f"No features passed for {target}. Inspect the data and screening rule.")
    pd.DataFrame(rows).to_csv(folder / "decisions.csv", index=False)
    return selected, rows


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Missing {SOURCE}. Place this script in Credit_risk/src and run notebooks/03_ETL.ipynb first."
        )
    df = pd.read_csv(SOURCE, dtype={"client_ID": str})
    expected = set(EXCLUDE) | set(NUMBERS + CATEGORIES + ["loan_percent_income"])
    if set(df.columns) != expected:
        raise ValueError(f"Check the cleaned CSV. Unexpected or missing columns: {set(df.columns) ^ expected}")
    if df.client_ID.dropna().duplicated().any():
        raise ValueError("Repeated client IDs need a split that keeps each customer in one group.")

    all_rows, summary = [], []
    for target in TARGETS:
        # Keep a loan for every target that has a recorded label.
        data = df.dropna(subset=[target])
        stratify = None if target == "loan_int_rate" else data[target]
        train, test = train_test_split(data, test_size=0.20, random_state=42, stratify=stratify)
        folder = REPORTS / target
        folder.mkdir(parents=True, exist_ok=True)
        selected, rows = choose_features(train, target, folder)
        all_rows.extend(rows)

        # Save the same split and the original values for Step 2.
        out = SELECTED / target
        out.mkdir(parents=True, exist_ok=True)
        schema = {"target": target, "numeric": [c for c in selected if c in NUMBERS],
                  "categorical": [c for c in selected if c in CATEGORIES]}
        ordered = schema["numeric"] + schema["categorical"]
        (out / "features.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
        for name, part in [("train", train), ("test", test)]:
            part[ordered + [target]].to_csv(out / f"{name}.csv", index=False)
        summary.append({"target": target, "train_rows": len(train), "test_rows": len(test),
                        "missing_labels": len(df) - len(data), "count": len(ordered),
                        "features": ", ".join(ordered)})
        print(f"{target} ({len(ordered)} features):", ", ".join(ordered))

    decisions = pd.DataFrame(all_rows)
    decisions.to_csv(REPORTS / "feature_decisions.csv", index=False)
    overview = decisions.pivot(index="feature", columns="target", values="selected")
    overview = overview.reindex(index=df.columns, columns=TARGETS)
    overview.replace({True: "Keep", False: "Leave out"}).to_csv(
        REPORTS / "selection_overview.csv", index_label="feature")
    pd.DataFrame(summary).to_csv(REPORTS / "selected_features.csv", index=False)
    print(f"Selection report saved in {REPORTS}")
    print("Selection complete. Next run python src/preprocessing.py")


if __name__ == "__main__":
    main()
