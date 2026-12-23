import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

REQUIRED_INPUT_COLUMNS = [
    "annual_income",
    "total_debt",
    "credit_limit",
    "current_balance",
    "late_payments_12m",
    "credit_history_years",
    "open_accounts",
    "employment_type",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["debt_to_income"] = data["total_debt"] / np.maximum(data["annual_income"], 1)
    data["credit_utilization"] = data["current_balance"] / np.maximum(data["credit_limit"], 1)
    data["avg_balance_per_account"] = data["current_balance"] / np.maximum(data["open_accounts"], 1)
    return data


def generate_credit_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    annual_income = rng.integers(15000, 200000, size=n_samples)
    total_debt = (annual_income * rng.uniform(0.05, 0.85, size=n_samples)).astype(int)
    credit_limit = rng.integers(3000, 100000, size=n_samples)
    current_balance = (credit_limit * rng.uniform(0.02, 0.95, size=n_samples)).astype(int)
    late_payments_12m = rng.choice(
        [0, 1, 2, 3, 4, 5, 6],
        size=n_samples,
        p=[0.52, 0.20, 0.12, 0.07, 0.04, 0.03, 0.02],
    )
    credit_history_years = rng.integers(0, 25, size=n_samples)
    open_accounts = rng.integers(1, 15, size=n_samples)
    employment_type = rng.choice(
        ["Full-Time", "Self-Employed", "Part-Time", "Unemployed"],
        size=n_samples,
        p=[0.62, 0.18, 0.12, 0.08],
    )

    dti = total_debt / np.maximum(annual_income, 1)
    util = current_balance / np.maximum(credit_limit, 1)
    emp_bonus = np.where(
        employment_type == "Full-Time",
        0.8,
        np.where(
            employment_type == "Self-Employed",
            0.3,
            np.where(employment_type == "Part-Time", -0.2, -1.2),
        ),
    )

    score_logit = (
        1.6
        - 2.4 * dti
        - 1.8 * util
        - 0.65 * late_payments_12m
        + 0.06 * credit_history_years
        + emp_bonus
        + rng.normal(0, 0.45, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-score_logit))
    creditworthy = (prob >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "annual_income": annual_income,
            "total_debt": total_debt,
            "credit_limit": credit_limit,
            "current_balance": current_balance,
            "late_payments_12m": late_payments_12m,
            "credit_history_years": credit_history_years,
            "open_accounts": open_accounts,
            "employment_type": employment_type,
            "creditworthy": creditworthy,
        }
    )
    return add_engineered_features(df)


def train_credit_models() -> dict:
    df = generate_credit_dataset()
    X = df.drop(columns=["creditworthy"])
    y = df["creditworthy"]

    numeric_features = [
        "annual_income",
        "total_debt",
        "credit_limit",
        "current_balance",
        "late_payments_12m",
        "credit_history_years",
        "open_accounts",
        "debt_to_income",
        "credit_utilization",
        "avg_balance_per_account",
    ]
    categorical_features = ["employment_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = {}
    metrics_rows = []

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
                "Precision": round(float(precision_score(y_test, y_pred)), 3),
                "Recall": round(float(recall_score(y_test, y_pred)), 3),
                "F1-Score": round(float(f1_score(y_test, y_pred)), 3),
                "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 3),
            }
        )

    results_df = pd.DataFrame(metrics_rows).sort_values(by="ROC-AUC", ascending=False)
    return {"pipelines": pipelines, "results": results_df}


def predict_applicant(pipeline: Pipeline, applicant: dict) -> tuple[int, float]:
    df = pd.DataFrame([applicant])
    df = add_engineered_features(df)
    pred = int(pipeline.predict(df)[0])
    prob = float(pipeline.predict_proba(df)[0][1])
    return pred, prob


def score_batch_applicants(pipeline: Pipeline, raw_df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    clean_df = raw_df.copy()
    clean_df["employment_type"] = clean_df["employment_type"].astype(str)
    for col in [
        "annual_income",
        "total_debt",
        "credit_limit",
        "current_balance",
        "late_payments_12m",
        "credit_history_years",
        "open_accounts",
    ]:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce").fillna(0)

    featured_df = add_engineered_features(clean_df)
    preds = pipeline.predict(featured_df)
    probs = pipeline.predict_proba(featured_df)[:, 1]

    out = raw_df.copy()
    out["debt_to_income_pct"] = (featured_df["debt_to_income"] * 100).round(1)
    out["credit_utilization_pct"] = (featured_df["credit_utilization"] * 100).round(1)
    out["approval_prob_pct"] = (probs * 100).round(1)
    out["estimated_score"] = (300 + probs * 550).astype(int)
    out["decision"] = np.where(preds == 1, "Creditworthy", "High Risk")
    return out


def build_sample_batch(n: int = 12, seed: int = 101) -> pd.DataFrame:
    df = generate_credit_dataset(n_samples=n, seed=seed)
    return df[REQUIRED_INPUT_COLUMNS].reset_index(drop=True)