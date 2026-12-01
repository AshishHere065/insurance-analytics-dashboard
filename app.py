import altair as alt
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Insurance Analytics",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Insurance Analytics Dashboard")

FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]

REGION_MAP = {
    "Southwest": 1,
    "Southeast": 2,
    "Northwest": 3,
    "Northeast": 4,
}


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("insurance_project_enriched.csv")

    df["sex"] = (
        df["sex"].astype(str).str.strip().str.lower()
        .map({"female": 0, "male": 1})
    )

    df["smoker"] = (
        df["smoker"].astype(str).str.strip().str.lower()
        .map({"no": 0, "yes": 1})
    )

    df["region"] = (
        df["region"].astype(str).str.strip().str.lower()
        .map({
            "southwest": 1,
            "southeast": 2,
            "northwest": 3,
            "northeast": 4,
        })
    )

    return df


# ---------------- TRAIN & EVALUATE MODELS ----------------

@st.cache_resource
def train_models():
    df = load_data()

    required = FEATURES + [
        "charges",
        "claim_settlement_amount",
        "fraud_flag_synthetic",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required).copy()

    X = df[FEATURES]
    y_charges = df["charges"]
    y_claim = df["claim_settlement_amount"]
    y_fraud = df["fraud_flag_synthetic"]

    if y_fraud.nunique() < 2:
        raise ValueError("The fraud target must contain at least two classes.")

    # 80/20 split for evaluating regression models (Charges & Claim Settlement)
    X_tr_r, X_te_r, y_tr_ch, y_te_ch, y_tr_cl, y_te_cl = train_test_split(
        X, y_charges, y_claim, test_size=0.2, random_state=42
    )

    charge_regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    claim_regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    reg_scores = []
    for name in claim_regressors:
        charge_regressors[name].fit(X_tr_r, y_tr_ch)
        r2_ch = r2_score(y_te_ch, charge_regressors[name].predict(X_te_r))
        charge_regressors[name].fit(X, y_charges)

        claim_regressors[name].fit(X_tr_r, y_tr_cl)
        r2_cl = r2_score(y_te_cl, claim_regressors[name].predict(X_te_r))
        claim_regressors[name].fit(X, y_claim)

        reg_scores.append({
            "Model": name,
            "Hospital Bill R²": round(r2_ch, 3),
            "Claim Payout R²": round(r2_cl, 3),
        })

    # 80/20 stratified split for evaluating fraud classification models
    X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
        X, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud
    )

    classifiers = {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0)),
    }

    clf_scores = []
    for name, model in classifiers.items():
        model.fit(X_tr_f, y_tr_f)
        acc = accuracy_score(y_te_f, model.predict(X_te_f))
        clf_scores.append({"Model": name, "Test Accuracy": f"{acc:.1%}"})
        model.fit(X, y_fraud)

    return (
        charge_regressors,
        claim_regressors,
        classifiers,
        pd.DataFrame(reg_scores),
        pd.DataFrame(clf_scores),
        df,
    )


# ---------------- LOAD MODELS ----------------

try:
    (
        charge_regressors,
        claim_regressors,
        classifiers,
        reg_scores_df,
        clf_scores_df,
        df,
    ) = train_models()

except FileNotFoundError:
    st.error(
        "CSV file not found. Put insurance_project_enriched.csv "
        "in the same folder as app.py."
    )
    st.stop()

except Exception as e:
    st.error(f"Could not load or train models: {e}")
    st.stop()


# ---------------- CUSTOMER INPUT FORM ----------------

def customer_form(form_key):
    with st.form(form_key):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            sex = st.selectbox("Sex", ["Female", "Male"])
            bmi = st.number_input(
                "BMI", min_value=10.0, max_value=70.0, value=28.0, step=0.1
            )

        with col2:
            children = st.number_input(
                "Number of Children", min_value=0, max_value=10, value=2
            )
            smoker = st.selectbox("Smoker?", ["No", "Yes"])
            region = st.selectbox(
                "Region", ["Southwest", "Southeast", "Northwest", "Northeast"]
            )

        submitted = st.form_submit_button("Run Prediction", type="primary")

    new_data = pd.DataFrame(
        [
            {
                "age": age,
                "sex": 1 if sex == "Male" else 0,
                "bmi": bmi,
                "children": children,
                "smoker": 1 if smoker == "Yes" else 0,
                "region": REGION_MAP[region],
            }
        ],
        columns=FEATURES,
    )

    return submitted, new_data


# ---------------- TOP NAVIGATION ----------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Overview",
    "💰 Claim Prediction",
    "🛡️ Fraud Detection",
    "📊 Analytics",
])


# ---------------- OVERVIEW ----------------

with tab1:
    st.header("Project Overview")

    st.write(
        "This application uses supervised machine learning to estimate total hospital "
        "charges, insurance claim settlement payouts, and synthetic fraud flags."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", f"{len(df):,}")
    col2.metric("Regression Models", f"{len(claim_regressors)} (×2 Targets)")
    col3.metric("Classification Models", len(classifiers))

    st.subheader("Model Performance (80/20 Train-Test Split)")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Bill & Claim Regression ($R^2$)**")
        st.dataframe(reg_scores_df, use_container_width=True, hide_index=True)
    with m2:
        st.markdown("**Fraud Flag Classification**")
        st.dataframe(clf_scores_df, use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


# ---------------- CLAIM PREDICTION ----------------

with tab2:
    st.header("💰 Hospital Bill & Insurance Claim Prediction")

    st.write(
        "Enter customer details to estimate the total hospital bill (charges), "
        "the approved insurance payout (claim settlement), and estimated out-of-pocket cost."
    )

    submitted, new_claim = customer_form("claim_form")

    if submitted:
        results = []
        for name in claim_regressors:
            est_charge = charge_regressors[name].predict(new_claim)[0]
            est_claim = claim_regressors[name].predict(new_claim)[0]
            out_of_pocket = max(0.0, est_charge - est_claim)

            results.append({
                "Model": name,
                "Estimated Hospital Bill (Charges)": round(est_charge, 2),
                "Estimated Insurance Payout (Claim)": round(est_claim, 2),
                "Estimated Out-of-Pocket": round(out_of_pocket, 2),
            })

        comp_df = pd.DataFrame(results)
        rf_row = comp_df[comp_df["Model"] == "Random Forest"].iloc[0]

        st.subheader("Random Forest Summary Estimate")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Est. Hospital Bill (Charges)",
            f"{rf_row['Estimated Hospital Bill (Charges)']:,.2f}",
        )
        c2.metric(
            "Est. Insurance Payout (Claim)",
            f"{rf_row['Estimated Insurance Payout (Claim)']:,.2f}",
        )
        c3.metric(
            "Est. Out-of-Pocket Cost",
            f"{rf_row['Estimated Out-of-Pocket']:,.2f}",
        )

        st.subheader("All Models Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        chart_df = comp_df.set_index("Model")[
            [
                "Estimated Hospital Bill (Charges)",
                "Estimated Insurance Payout (Claim)",
            ]
        ]
        st.bar_chart(chart_df)

        st.info(
            "These are experimental estimates based on your dataset, "
            "not guaranteed insurance payouts."
        )


# ---------------- FRAUD DETECTION ----------------

with tab3:
    st.header("🛡️ Synthetic Fraud-Flag Prediction")

    st.warning(
        "The fraud target is synthetic. These model outputs are "
        "experimental flags, not verified fraud findings."
    )

    submitted, new_claim = customer_form("fraud_form")

    if submitted:
        results = []

        for name, model in classifiers.items():
            prediction = int(model.predict(new_claim)[0])
            results.append(
                {
                    "Model": name,
                    "Predicted Flag": prediction,
                    "Interpretation": (
                        "Flagged (1)" if prediction == 1 else "Not flagged (0)"
                    ),
                }
            )

        results_df = pd.DataFrame(results)

        st.subheader("Predictions from All Six Models")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        flagged_count = int((results_df["Predicted Flag"] == 1).sum())

        c1, c2 = st.columns(2)
        c1.metric("Models Flagging Input", f"{flagged_count} / 6")
        c2.metric("Models Not Flagging", f"{6 - flagged_count} / 6")

        st.caption(
            "Agreement between models does not prove fraud. "
            "Do not use these experimental predictions alone "
            "to make real-world decisions."
        )


# ---------------- ANALYTICS ----------------

with tab4:
    st.header("📊 Insurance Analytics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg. Hospital Bill (Charges)", f"{df['charges'].mean():,.2f}")
    col2.metric(
        "Avg. Insurance Payout (Claim)", f"{df['claim_settlement_amount'].mean():,.2f}"
    )
    col3.metric("Average BMI", f"{df['bmi'].mean():.2f}")
    col4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Claim Settlement Amount Distribution")
    bins = pd.cut(df["claim_settlement_amount"], bins=10)
    binned_claims = bins.value_counts().sort_index()
    chart_df = pd.DataFrame(
        {
            "Claim Range": [
                f"{int(i.left):,} - {int(i.right):,}" for i in binned_claims.index
            ],
            "Customers": binned_claims.values,
        }
    )

    chart = (
        alt.Chart(chart_df)
        .mark_bar(color="#60a5fa")
        .encode(
            x=alt.X("Claim Range:N", sort=None, title="Claim Amount Range"),
            y=alt.Y("Customers:Q", title="Number of Customers"),
            tooltip=["Claim Range", "Customers"],
        )
    )
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Average Hospital Bill vs. Claim Payout by Smoking Status")
    smoker_summary = df.groupby("smoker")[
        ["charges", "claim_settlement_amount"]
    ].mean()
    smoker_summary.index = [
        "Non-smoker" if value == 0 else "Smoker" for value in smoker_summary.index
    ]
    smoker_summary.columns = [
        "Avg. Hospital Bill (Charges)",
        "Avg. Insurance Payout (Claim)",
    ]
    st.bar_chart(smoker_summary)

    st.subheader("Correlation Matrix")
    numeric_df = df.select_dtypes(include="number")
    st.dataframe(numeric_df.corr().round(2), use_container_width=True)

    st.subheader("Full Dataset")
    st.dataframe(df, use_container_width=True)