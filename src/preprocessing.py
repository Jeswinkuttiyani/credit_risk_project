from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_percent_income", "cb_person_cred_hist_length"]
categorical = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
features = numeric + categorical

def make_preprocessor():
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical)
    ])


# Data preparation (run from the main Credit_risk folder)
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data():
    df = pd.read_csv('data/processed/Credit_Risk_Cleaned.csv', dtype={'client_ID': str})
    targets = ['loan_grade', 'loan_int_rate', 'loan_status']
    print('Dataset shape:', df.shape)
    print(df[features + targets].isnull().sum())

    if df['client_ID'].dropna().duplicated().any():
        raise ValueError('Repeated client IDs require a group-based split.')

    summary = []
    for target in targets:
        # Remove missing labels only for the current target.
        data = df.dropna(subset=[target])
        X = data[features]
        y = data[target]
        stratify = None if target == 'loan_int_rate' else y
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
        folder = 'data/processed/' + target
        os.makedirs(folder, exist_ok=True)
        X_train.to_csv(folder + '/X_train.csv', index=False)
        X_test.to_csv(folder + '/X_test.csv', index=False)
        y_train.to_csv(folder + '/y_train.csv', index=False)
        y_test.to_csv(folder + '/y_test.csv', index=False)
        pd.Series(X_test.index, name='source_row').to_csv(folder + '/test_rows.csv', index=False)
        summary.append({'target': target, 'train_rows': len(X_train),
                        'test_rows': len(X_test), 'missing_labels': len(df) - len(data)})

    os.makedirs('reports', exist_ok=True)
    summary = pd.DataFrame(summary)
    summary.to_csv('reports/Preprocessing_Summary.csv', index=False)
    print(summary.to_string(index=False))


# Model scripts import make_preprocessor() and fit it inside a model Pipeline.
# Save the full fitted pipeline with joblib for Flask predictions.
# Importing this file does not rerun data preparation.
if __name__ == '__main__':
    prepare_data()
