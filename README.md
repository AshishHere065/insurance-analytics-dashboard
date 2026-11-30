# Insurance Claim Prediction & Fraud Analytics Dashboard

An interactive Machine Learning web application built with **Python**, **Scikit-Learn**, and **Streamlit** to estimate insurance claim settlement amounts and evaluate synthetic fraud risk flags across 1,338 policyholder records.

## Key Features
- **Claim Amount Prediction (Regression):** Compares predictions across Linear Regression, Decision Tree Regressor, and Random Forest Regressor ($R^2 = 0.853$ on test split).
- **Fraud Risk Flagging (Classification):** Evaluates policyholder inputs across 6 classifiers (Random Forest, Decision Tree, Logistic Regression, Linear SVM, KNN, and Gaussian Naive Bayes) with `StandardScaler` preprocessing pipelines.
- **Exploratory Analytics:** Interactive visualizations of claim distributions, smoker vs. non-smoker claim averages, and feature correlations.

## Tech Stack
- **Data Processing & ML:** Python, Pandas, Scikit-Learn
- **Dashboard & Visualization:** Streamlit, Altair

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py