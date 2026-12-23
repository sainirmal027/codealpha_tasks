# Software Requirements Specification (SRS)
## MedPulse AI — Multi-Disease Clinical Risk Screening System

### 1. Purpose
Build a fast, modular machine learning web application for **CodeAlpha Task 4: Disease Prediction from Medical Data** to estimate disease risk across **Heart Disease**, **Diabetes**, and **Breast Cancer** using structured patient and clinical attributes.

### 2. Scope
- **Conditions Supported:** Heart Disease, Diabetes, and Breast Cancer.
- **Algorithms Evaluated:** Support Vector Machine (`SVC` RBF), `Logistic Regression`, `Random Forest`, and `XGBoost` (with automatic `Gradient Boosting` fallback if `xgboost` is not installed).
- **Workflows:** Single-patient interactive screening, multi-model consensus voting, bulk CSV cohort scoring with downloadable results, and test-set metric comparisons.

### 3. Functional Requirements
- **FR-1 (Condition Switching):** Users can switch between Heart Disease, Diabetes, and Breast Cancer to load condition-specific clinical inputs, engineered features, and trained pipelines.
- **FR-2 (Feature Engineering & Preprocessing):** Compute domain features (`cardio_strain_index`, `age_hr_ratio`, `metabolic_risk_score`, `area_to_radius_ratio`) and apply `StandardScaler` + `OneHotEncoder` inside a `scikit-learn` `Pipeline`.
- **FR-3 (Risk Prediction & Consensus):** Output risk probability, risk tier/label, and model agreement across all trained classifiers for a patient profile.
- **FR-4 (Batch CSV Scoring):** Accept uploaded CSV files (or sample patient rows), validate required columns, score rows in bulk, and export results as CSV.
- **FR-5 (Model Evaluation):** Display `Accuracy`, `Precision`, `Recall`, `F1-Score`, and `ROC-AUC` on a stratified 80/20 holdout split.

### 4. Non-Functional Requirements
- **Performance:** Cache trained model bundles via `@st.cache_resource` for instant UI updates.
- **Maintainability:** Keep ML training, feature engineering, and batch inference in `src/model.py` and UI rendering in `src/app.py`.
- **Safety Notice:** Educational/decision-support demonstration only; not a substitute for licensed medical diagnosis.