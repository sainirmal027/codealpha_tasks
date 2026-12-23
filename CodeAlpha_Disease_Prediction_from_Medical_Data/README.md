# MedPulse AI — Disease Prediction from Medical Data (CodeAlpha Task 4)

Streamlit web application for predicting risk across **Heart Disease**, **Diabetes**, and **Breast Cancer** using classification pipelines (`SVM`, `Logistic Regression`, `Random Forest`, and `XGBoost` with `Gradient Boosting` fallback).

## Project Structure
- `SRS.md` — Software Requirements Specification
- `src/model.py` — Data generation, domain feature engineering, pipeline training, and single/batch prediction helpers
- `src/app.py` — Streamlit UI with condition switching, risk probability gauge, batch CSV scoring/export, and evaluation metrics
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run src\app.py