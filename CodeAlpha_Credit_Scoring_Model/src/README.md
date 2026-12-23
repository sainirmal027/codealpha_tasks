# CodeAlpha Credit Scoring Model

## Overview
A machine learning credit scoring model that evaluates an individual's creditworthiness from financial history and engineered risk ratios.

## Engineered Features
- **Debt-to-Income Ratio (`debt_to_income_ratio`)**: `total_debt / (annual_income + 1)`
- **Credit Utilization Ratio (`credit_utilization_ratio`)**: `current_balance / (credit_limit + 1)`
- **Average Debt per Account (`avg_debt_per_account`)**: `total_debt / max(open_accounts, 1)`
- **Payment Discipline Score (`payment_discipline_score`)**: Derived from recent 12-month late payments

## Models & Evaluation Metrics
Trained and compared **Logistic Regression**, **Decision Tree**, and **Random Forest** using:
- **Precision**
- **Recall**
- **F1-Score**
- **ROC-AUC**

## How to Run
```bash
pip install -r requirements.txt
python src/model.py
streamlit run app.py