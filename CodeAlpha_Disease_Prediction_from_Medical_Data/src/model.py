import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

DISEASE_CONFIGS = {
    "Heart Disease": {
        "required_cols": [
            "age",
            "sex",
            "resting_bp",
            "cholesterol",
            "fasting_bs_high",
            "max_hr",
            "exercise_angina",
            "st_depression",
        ],
        "numeric_cols": [
            "age",
            "resting_bp",
            "cholesterol",
            "max_hr",
            "st_depression",
            "cardio_strain_index",
            "age_hr_ratio",
        ],
        "categorical_cols": ["sex", "fasting_bs_high", "exercise_angina"],
        "target_label": "Cardiac Risk",
    },
    "Diabetes": {
        "required_cols": [
            "age",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree",
            "family_history",
        ],
        "numeric_cols": [
            "age",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree",
            "metabolic_risk_score",
        ],
        "categorical_cols": ["family_history"],
        "target_label": "Glycemic Risk",
    },
    "Breast Cancer": {
        "required_cols": [
            "age",
            "mean_radius",
            "mean_texture",
            "mean_perimeter",
            "mean_area",
            "mean_smoothness",
            "mean_compactness",
            "family_history",
        ],
        "numeric_cols": [
            "age",
            "mean_radius",
            "mean_texture",
            "mean_perimeter",
            "mean_area",
            "mean_smoothness",
            "mean_compactness",
            "area_to_radius_ratio",
        ],
        "categorical_cols": ["family_history"],
        "target_label": "Oncology Risk",
    },
}


def add_medical_features(df: pd.DataFrame, disease: str) -> pd.DataFrame:
    data = df.copy()
    if disease == "Heart Disease":
        data["cardio_strain_index"] = (
            (data["cholesterol"] / 200.0)
            + (data["resting_bp"] / 120.0)
            + data["st_depression"]
        )
        data["age_hr_ratio"] = np.maximum(data["age"], 1) / np.maximum(data["max_hr"], 1)
    elif disease == "Diabetes":
        data["metabolic_risk_score"] = (data["glucose"] / 100.0) * (data["bmi"] / 25.0)
    elif disease == "Breast Cancer":
        data["area_to_radius_ratio"] = data["mean_area"] / np.maximum(data["mean_radius"], 0.1)
    return data


def generate_medical_dataset(disease: str, n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if disease == "Heart Disease":
        age = rng.integers(28, 78, size=n_samples)
        sex = rng.choice(["Male", "Female"], size=n_samples, p=[0.58, 0.42])
        resting_bp = rng.integers(95, 195, size=n_samples)
        cholesterol = rng.integers(140, 360, size=n_samples)
        fasting_bs_high = rng.choice(["No", "Yes"], size=n_samples, p=[0.82, 0.18])
        max_hr = rng.integers(85, 200, size=n_samples)
        exercise_angina = rng.choice(["No", "Yes"], size=n_samples, p=[0.72, 0.28])
        st_depression = np.round(rng.uniform(0.0, 4.5, size=n_samples), 1)

        logit = (
            -3.8
            + 0.045 * (age - 45)
            + 0.018 * (resting_bp - 120)
            + 0.011 * (cholesterol - 190)
            - 0.022 * (max_hr - 145)
            + 0.75 * st_depression
            + np.where(sex == "Male", 0.55, -0.25)
            + np.where(fasting_bs_high == "Yes", 0.5, 0.0)
            + np.where(exercise_angina == "Yes", 1.15, 0.0)
            + rng.normal(0, 0.5, size=n_samples)
        )
        target = ((1 / (1 + np.exp(-logit))) >= 0.5).astype(int)

        df = pd.DataFrame(
            {
                "age": age,
                "sex": sex,
                "resting_bp": resting_bp,
                "cholesterol": cholesterol,
                "fasting_bs_high": fasting_bs_high,
                "max_hr": max_hr,
                "exercise_angina": exercise_angina,
                "st_depression": st_depression,
                "target": target,
            }
        )

    elif disease == "Diabetes":
        age = rng.integers(20, 75, size=n_samples)
        glucose = rng.integers(70, 220, size=n_samples)
        blood_pressure = rng.integers(55, 120, size=n_samples)
        skin_thickness = rng.integers(10, 55, size=n_samples)
        insulin = rng.integers(15, 320, size=n_samples)
        bmi = np.round(rng.uniform(18.0, 46.0, size=n_samples), 1)
        diabetes_pedigree = np.round(rng.uniform(0.1, 2.2, size=n_samples), 2)
        family_history = rng.choice(["No", "Yes"], size=n_samples, p=[0.65, 0.35])

        logit = (
            -5.2
            + 0.032 * (glucose - 105)
            + 0.085 * (bmi - 25.0)
            + 0.025 * (age - 35)
            + 0.75 * diabetes_pedigree
            + 0.008 * (blood_pressure - 75)
            + np.where(family_history == "Yes", 0.7, 0.0)
            + rng.normal(0, 0.5, size=n_samples)
        )
        target = ((1 / (1 + np.exp(-logit))) >= 0.5).astype(int)

        df = pd.DataFrame(
            {
                "age": age,
                "glucose": glucose,
                "blood_pressure": blood_pressure,
                "skin_thickness": skin_thickness,
                "insulin": insulin,
                "bmi": bmi,
                "diabetes_pedigree": diabetes_pedigree,
                "family_history": family_history,
                "target": target,
            }
        )

    else:
        age = rng.integers(25, 80, size=n_samples)
        mean_radius = np.round(rng.uniform(7.0, 25.0, size=n_samples), 2)
        mean_texture = np.round(rng.uniform(10.0, 32.0, size=n_samples), 2)
        mean_perimeter = np.round(mean_radius * rng.uniform(6.1, 6.6, size=n_samples), 1)
        mean_area = np.round(np.pi * (mean_radius**2) * rng.uniform(0.92, 1.08, size=n_samples), 1)
        mean_smoothness = np.round(rng.uniform(0.06, 0.15, size=n_samples), 3)
        mean_compactness = np.round(rng.uniform(0.03, 0.32, size=n_samples), 3)
        family_history = rng.choice(["No", "Yes"], size=n_samples, p=[0.74, 0.26])

        logit = (
            -4.6
            + 0.32 * (mean_radius - 13.5)
            + 0.08 * (mean_texture - 18.0)
            + 18.0 * (mean_smoothness - 0.095)
            + 8.5 * (mean_compactness - 0.12)
            + 0.02 * (age - 45)
            + np.where(family_history == "Yes", 0.55, 0.0)
            + rng.normal(0, 0.5, size=n_samples)
        )
        target = ((1 / (1 + np.exp(-logit))) >= 0.5).astype(int)

        df = pd.DataFrame(
            {
                "age": age,
                "mean_radius": mean_radius,
                "mean_texture": mean_texture,
                "mean_perimeter": mean_perimeter,
                "mean_area": mean_area,
                "mean_smoothness": mean_smoothness,
                "mean_compactness": mean_compactness,
                "family_history": family_history,
                "target": target,
            }
        )

    return add_medical_features(df, disease)


def train_disease_models(disease: str) -> dict:
    cfg = DISEASE_CONFIGS[disease]
    df = generate_medical_dataset(disease)
    X = df.drop(columns=["target"])
    y = df["target"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cfg["numeric_cols"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cfg["categorical_cols"]),
        ]
    )

    boosting_model = (
        XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=42,
        )
        if HAS_XGBOOST
        else GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)
    )
    boosting_label = "XGBoost" if HAS_XGBOOST else "Gradient Boosting"

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "SVM (RBF)": SVC(C=1.2, kernel="rbf", probability=True, random_state=42),
        boosting_label: boosting_model,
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
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 3),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 3),
                "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 3),
                "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 3),
            }
        )

    results_df = pd.DataFrame(metrics_rows).sort_values(by="ROC-AUC", ascending=False)
    return {"pipelines": pipelines, "results": results_df, "boosting_label": boosting_label}


def predict_patient(pipeline: Pipeline, patient: dict, disease: str) -> tuple[int, float]:
    df = pd.DataFrame([patient])
    df = add_medical_features(df, disease)
    pred = int(pipeline.predict(df)[0])
    prob = float(pipeline.predict_proba(df)[0][1])
    return pred, prob


def classify_triage_band(prob: float) -> tuple[str, str]:
    if prob >= 0.70:
        return "Priority Clinical Review", "#F43F5E"
    if prob >= 0.40:
        return "Follow-Up Recommended", "#FBBF24"
    return "Routine Monitor", "#34D399"


def score_patient_batch(pipeline: Pipeline, raw_df: pd.DataFrame, disease: str) -> pd.DataFrame:
    cfg = DISEASE_CONFIGS[disease]
    req_cols = cfg["required_cols"]
    missing = [c for c in req_cols if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {disease}: {', '.join(missing)}")

    clean_df = raw_df.copy()
    for col in req_cols:
        if col in cfg["categorical_cols"]:
            clean_df[col] = clean_df[col].astype(str)
        else:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce").fillna(0)

    feat_df = add_medical_features(clean_df, disease)
    preds = pipeline.predict(feat_df)
    probs = pipeline.predict_proba(feat_df)[:, 1]

    out = raw_df.copy()
    out["risk_probability_pct"] = (probs * 100).round(1)
    out["triage_band"] = [classify_triage_band(float(p))[0] for p in probs]
    out["binary_flag"] = np.where(preds == 1, "Elevated Risk", "Low Risk")
    return out


def get_sample_patient_batch(disease: str, n: int = 12, seed: int = 202) -> pd.DataFrame:
    cfg = DISEASE_CONFIGS[disease]
    df = generate_medical_dataset(disease, n_samples=n, seed=seed)
    return df[cfg["required_cols"]].reset_index(drop=True)