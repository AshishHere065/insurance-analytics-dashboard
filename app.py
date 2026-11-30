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
        "claim_settlement_amount",
        "fraud_flag_synthetic",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required).copy()

    X = df[FEATURES]
    y_claim = df["claim_settlement_amount"]
    y_fraud = df["fraud_flag_synthetic"]

    if y_fraud.nunique() < 2:
        raise ValueError("The fraud target must contain at least two classes.")

    # 80/20 split for evaluation metrics, then fit on full dataset for predictions
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X, y_claim, test_size=0.2, random_state=42
    )

    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    reg_scores = []
    for name, model in regressors.items():
        model.fit(X_tr_c, y_tr_c)
        r2 = r2_score(y_te_c, model.predict(X_te_c))
        reg_scores.append({"Model": name, "Test R² Score": round(r2, 3)})
        model.fit(X, y_claim)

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
        regressors,
        classifiers,
        pd.DataFrame(reg_scores),
        pd.DataFrame(clf_scores),
        df,
    )


# ---------------- LOAD MODELS ----------------

try:
    regressors, classifiers, reg_scores_df, clf_scores_df, df = train_models()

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


# ---------------- SIDEBAR NAVIGATION ----------------

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Claim Prediction", "Fraud Detection", "Analytics"],
)


# ---------------- OVERVIEW ----------------

if page == "Overview":
    st.header("Project Overview")

    st.write(
        "This application uses supervised machine learning to estimate insurance "
        "claim settlement amounts and predict synthetic fraud flags."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", f"{len(df):,}")
    col2.metric("Regression Models", len(regressors))
    col3.metric("Classification Models", len(classifiers))

    st.subheader("Model Performance (80/20 Train-Test Split)")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Claim Amount Regression**")
        st.dataframe(reg_scores_df, use_container_width=True, hide_index=True)
    with m2:
        st.markdown("**Fraud Flag Classification**")
        st.dataframe(clf_scores_df, use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


# ---------------- CLAIM PREDICTION ----------------

elif page == "Claim Prediction":
    st.header("💰 Insurance Claim Prediction")

    st.write("Enter customer details to compare three estimated claim amounts.")

    submitted, new_claim = customer_form("claim_form")

    if submitted:
        pred_lr = regressors["Linear Regression"].predict(new_claim)[0]
        pred_dt = regressors["Decision Tree"].predict(new_claim)[0]
        pred_rf = regressors["Random Forest"].predict(new_claim)[0]

        st.subheader("Estimated Claim Amounts")

        c1, c2, c3 = st.columns(3)
        c1.metric("Linear Regression", f"{pred_lr:,.2f}")
        c2.metric("Decision Tree", f"{pred_dt:,.2f}")
        c3.metric("Random Forest", f"{pred_rf:,.2f}")

        comparison = pd.DataFrame(
            {
                "Model": ["Linear Regression", "Decision Tree", "Random Forest"],
                "Estimated Amount": [pred_lr, pred_dt, pred_rf],
            }
        )

        st.subheader("Model Comparison")
        st.bar_chart(comparison.set_index("Model"))

        st.info(
            "These are experimental estimates based on your dataset, "
            "not guaranteed insurance payouts."
        )


# ---------------- FRAUD DETECTION ----------------

elif page == "Fraud Detection":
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

elif page == "Analytics":
    st.header("📊 Insurance Analytics")

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Average Claim Amount", f"{df['claim_settlement_amount'].mean():,.2f}"
    )
    col2.metric("Average BMI", f"{df['bmi'].mean():.2f}")
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Claim Amount Distribution")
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

    st.subheader("Average Claim by Smoking Status")
    smoker_summary = df.groupby("smoker")["claim_settlement_amount"].mean()
    smoker_summary.index = [
        "Non-smoker" if value == 0 else "Smoker" for value in smoker_summary.index
    ]
    st.bar_chart(smoker_summary)

    st.subheader("Correlation Matrix")
    numeric_df = df.select_dtypes(include="number")
    st.dataframe(numeric_df.corr().round(2), use_container_width=True)

    st.subheader("Full Dataset")
    st.dataframe(df, use_container_width=True)