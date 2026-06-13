"""
app_churn.py
============
Customer Churn Prediction — an end-to-end, self-contained Streamlit application.

What this app does
------------------
1.  Generates a realistic synthetic telecom customer dataset (no external files).
2.  Performs several clearly commented data-cleaning / preprocessing steps.
3.  Trains a classifier (RandomForest or LogisticRegression) to predict churn.
4.  Reports model quality: accuracy, ROC-AUC, confusion matrix and feature
    importance, all visualised with Plotly.
5.  Lets the user score a *brand new* customer in real time from the sidebar.

Run it with:
    streamlit run app_churn.py

Only the following libraries are used: streamlit, pandas, numpy, scikit-learn,
plotly, scipy (transitively via sklearn).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Page configuration                                                          #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

# Categorical levels reused across data generation, cleaning and the UI.
CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
INTERNET_SERVICES = ["DSL", "Fiber optic", "No"]
PAYMENT_METHODS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer",
    "Credit card",
]
YES_NO = ["Yes", "No"]


# --------------------------------------------------------------------------- #
# 1. Synthetic data generation                                                #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Generating synthetic customer data…")
def generate_customer_data(n_customers: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic telecom-style customer table.

    The churn label is produced from a hidden logistic relationship so that the
    classifier has a genuine signal to learn (short tenure, high monthly charges,
    month-to-month contracts and fiber optic service all increase churn risk).

    Parameters
    ----------
    n_customers:
        Number of customer rows to create.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Raw (intentionally slightly "dirty") customer data.
    """
    rng = np.random.default_rng(seed)

    # --- Core numeric / categorical attributes -------------------------------
    tenure = rng.integers(0, 73, size=n_customers)                       # months
    monthly_charges = np.round(rng.normal(70, 30, size=n_customers), 2)  # USD
    contract = rng.choice(CONTRACT_TYPES, size=n_customers, p=[0.55, 0.25, 0.20])
    internet = rng.choice(INTERNET_SERVICES, size=n_customers, p=[0.35, 0.45, 0.20])
    payment = rng.choice(PAYMENT_METHODS, size=n_customers)
    senior = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    partner = rng.choice(YES_NO, size=n_customers, p=[0.48, 0.52])
    tech_support = rng.choice(YES_NO, size=n_customers, p=[0.40, 0.60])

    # Total charges is roughly tenure * monthly charges plus a little noise.
    total_charges = np.round(
        tenure * monthly_charges + rng.normal(0, 50, size=n_customers), 2
    )

    # --- Hidden "ground truth" churn probability -----------------------------
    # Build a linear score, then squash with the logistic function.
    score = (
        1.4
        - 0.045 * tenure                                   # loyal customers stay
        + 0.020 * (monthly_charges - 70)                   # pricey plans churn more
        + 0.9 * (contract == "Month-to-month")             # flexible contracts churn
        + 0.6 * (internet == "Fiber optic")                # fiber has higher churn
        + 0.4 * senior                                     # seniors churn slightly more
        - 0.4 * (tech_support == "Yes")                    # support reduces churn
        + rng.normal(0, 0.5, size=n_customers)             # irreducible noise
    )
    churn_probability = 1.0 / (1.0 + np.exp(-score))
    churn = (rng.random(n_customers) < churn_probability).astype(int)

    data = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n_customers)],
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "is_senior_citizen": senior,
            "has_partner": partner,
            "has_tech_support": tech_support,
            "churn": churn,
        }
    )

    # --- Deliberately inject "dirtiness" so cleaning steps are meaningful -----
    # (a) Sprinkle missing values into total_charges.
    missing_idx = rng.choice(n_customers, size=int(0.03 * n_customers), replace=False)
    data.loc[missing_idx, "total_charges"] = np.nan

    # (b) Create a handful of exact duplicate rows.
    dup_rows = data.sample(n=25, random_state=seed)
    data = pd.concat([data, dup_rows], ignore_index=True)

    # (c) Inject a few impossible negative charges (data-entry errors).
    bad_idx = rng.choice(len(data), size=15, replace=False)
    data.loc[bad_idx, "monthly_charges"] = -data.loc[bad_idx, "monthly_charges"].abs()

    return data


# --------------------------------------------------------------------------- #
# 2. Data cleaning / preprocessing                                            #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Cleaning data…")
def clean_customer_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Run a transparent, reproducible cleaning pipeline.

    Cleaning steps (each is commented inline below):
      1. Drop exact duplicate rows.
      2. Remove physically impossible negative charge values.
      3. Impute missing ``total_charges`` using the median.
      4. Cap monetary outliers at the 1st/99th percentile (winsorising).
    """
    df = raw.copy()

    # --- Cleaning step 1: remove exact duplicate customers -------------------
    # Duplicates bias the model and inflate accuracy on the duplicated rows.
    df = df.drop_duplicates(subset="customer_id").reset_index(drop=True)

    # --- Cleaning step 2: drop physically impossible values ------------------
    # Charges can never be negative; such rows are data-entry errors.
    df = df[df["monthly_charges"] >= 0].reset_index(drop=True)

    # --- Cleaning step 3: impute missing total_charges -----------------------
    # The median is robust to the skewed, heavy-tailed charge distribution.
    median_total = df["total_charges"].median()
    df["total_charges"] = df["total_charges"].fillna(median_total)

    # --- Cleaning step 4: winsorise (cap) monetary outliers ------------------
    # Extreme values can dominate distance/scale-sensitive models, so we clip
    # the long tails to the 1st and 99th percentiles.
    for col in ["monthly_charges", "total_charges"]:
        low, high = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lower=low, upper=high)

    return df


@st.cache_data(show_spinner=False)
def encode_features(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """One-hot encode categoricals and assemble the model matrix.

    Returns the feature matrix ``X``, the target ``y`` and the ordered list of
    feature column names (used later to align the single-customer prediction).
    """
    df = clean.copy()

    # Binary Yes/No columns -> 1/0 integers.
    for col in ["has_partner", "has_tech_support"]:
        df[col] = (df[col] == "Yes").astype(int)

    # One-hot encode the multi-level categoricals (drop_first avoids collinearity).
    df = pd.get_dummies(
        df,
        columns=["contract_type", "internet_service", "payment_method"],
        drop_first=True,
    )

    # Drop identifier and separate the target.
    y = df["churn"]
    X = df.drop(columns=["customer_id", "churn"])

    return X, y, list(X.columns)


# --------------------------------------------------------------------------- #
# 3. Model training                                                           #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Training model…")
def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    test_size: float,
    seed: int = 42,
) -> dict:
    """Train the chosen classifier and return everything the UI needs.

    A ``StandardScaler`` is fitted on the training split only (to avoid data
    leakage) and reused for the test split and for live predictions.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Feature scaling — important for LogisticRegression, harmless for trees.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1
        )
    else:  # Logistic Regression
        model = LogisticRegression(max_iter=1000, random_state=seed)

    model.fit(X_train_scaled, y_train)

    # Predictions and probabilities on the held-out test set.
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Feature importance: tree importances or absolute logistic coefficients.
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    importance_df = (
        pd.DataFrame({"feature": X.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    return {
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion": confusion_matrix(y_test, y_pred),
        "importance_df": importance_df,
        "fpr": fpr,
        "tpr": tpr,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


# --------------------------------------------------------------------------- #
# 4. Plotly helpers                                                           #
# --------------------------------------------------------------------------- #
def plot_confusion(matrix: np.ndarray) -> go.Figure:
    """Render the confusion matrix as an annotated heatmap."""
    labels = ["Stayed", "Churned"]
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
    )
    fig.update_layout(title="Confusion Matrix", coloraxis_showscale=False)
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal bar chart of the most influential features."""
    top = importance_df.head(top_n).iloc[::-1]  # reverse for nicest bar order
    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        title=f"Top {top_n} Feature Importances",
        xaxis_title="Importance",
        yaxis_title="",
        coloraxis_showscale=False,
    )
    return fig


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, auc: float) -> go.Figure:
    """ROC curve with the diagonal random-classifier reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={auc:.3f})",
                   line=dict(color="#2563eb", width=3))
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                   line=dict(color="grey", dash="dash"))
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return fig


def plot_churn_distribution(df: pd.DataFrame) -> go.Figure:
    """Bar chart showing the overall churn balance in the cleaned data."""
    counts = df["churn"].map({0: "Stayed", 1: "Churned"}).value_counts()
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map={"Stayed": "#16a34a", "Churned": "#dc2626"},
        labels={"x": "Outcome", "y": "Number of customers"},
    )
    fig.update_layout(title="Churn Distribution", showlegend=False)
    return fig


# --------------------------------------------------------------------------- #
# 5. Sidebar — controls + live single-customer prediction                     #
# --------------------------------------------------------------------------- #
def build_sidebar() -> dict:
    """Collect all interactive controls from the sidebar in one dictionary."""
    st.sidebar.header("⚙️ Model Settings")
    model_name = st.sidebar.selectbox(
        "Classifier", ["Random Forest", "Logistic Regression"]
    )
    n_customers = st.sidebar.slider(
        "Synthetic customers to generate", 1000, 10000, 5000, step=500
    )
    test_size = st.sidebar.slider("Test-set fraction", 0.1, 0.4, 0.25, step=0.05)

    st.sidebar.markdown("---")
    st.sidebar.header("🧑 Score a New Customer")
    # These inputs describe a brand new customer for real-time scoring.
    customer = {
        "tenure_months": st.sidebar.slider("Tenure (months)", 0, 72, 12),
        "monthly_charges": st.sidebar.slider("Monthly charges ($)", 0.0, 150.0, 70.0),
        "contract_type": st.sidebar.selectbox("Contract type", CONTRACT_TYPES),
        "internet_service": st.sidebar.selectbox("Internet service", INTERNET_SERVICES),
        "payment_method": st.sidebar.selectbox("Payment method", PAYMENT_METHODS),
        "is_senior_citizen": int(st.sidebar.checkbox("Senior citizen", value=False)),
        "has_partner": "Yes" if st.sidebar.checkbox("Has partner", True) else "No",
        "has_tech_support": "Yes" if st.sidebar.checkbox("Has tech support", False) else "No",
    }
    return {
        "model_name": model_name,
        "n_customers": n_customers,
        "test_size": test_size,
        "customer": customer,
    }


def build_customer_vector(customer: dict, feature_columns: list[str]) -> pd.DataFrame:
    """Turn the sidebar customer dict into a single-row, model-aligned frame.

    The same one-hot scheme used in :func:`encode_features` is reproduced here,
    then reindexed against the training feature columns so any level the user
    did not pick is filled with 0.
    """
    # total_charges is implied by tenure * monthly_charges for a new customer.
    total_charges = customer["tenure_months"] * customer["monthly_charges"]

    row = {
        "tenure_months": customer["tenure_months"],
        "monthly_charges": customer["monthly_charges"],
        "total_charges": total_charges,
        "is_senior_citizen": customer["is_senior_citizen"],
        "has_partner": 1 if customer["has_partner"] == "Yes" else 0,
        "has_tech_support": 1 if customer["has_tech_support"] == "Yes" else 0,
    }

    # Recreate the one-hot dummy columns (drop_first matched training).
    for level in CONTRACT_TYPES[1:]:
        row[f"contract_type_{level}"] = int(customer["contract_type"] == level)
    for level in INTERNET_SERVICES[1:]:
        row[f"internet_service_{level}"] = int(customer["internet_service"] == level)
    for level in PAYMENT_METHODS[1:]:
        row[f"payment_method_{level}"] = int(customer["payment_method"] == level)

    # Align to training columns; missing dummies become 0.
    return pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)


# --------------------------------------------------------------------------- #
# 6. Main application body                                                     #
# --------------------------------------------------------------------------- #
def main() -> None:
    """Wire everything together into the rendered Streamlit page."""
    st.title("📉 Customer Churn Prediction")
    st.markdown(
        "Predict which telecom customers are likely to **churn** using a "
        "machine-learning model trained on fully synthetic data."
    )

    controls = build_sidebar()

    # Pipeline: generate -> clean -> encode -> train (each step cached).
    raw = generate_customer_data(controls["n_customers"])
    clean = clean_customer_data(raw)
    X, y, feature_columns = encode_features(clean)
    results = train_model(
        X, y, controls["model_name"], controls["test_size"]
    )

    # --- Headline metrics ----------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{results['accuracy']:.1%}")
    col2.metric("ROC-AUC", f"{results['roc_auc']:.3f}")
    col3.metric("Overall churn rate", f"{clean['churn'].mean():.1%}")
    col4.metric("Customers (clean)", f"{len(clean):,}")

    st.markdown("---")

    # --- Live prediction for the sidebar customer ----------------------------
    st.subheader("🔮 Real-time Prediction for the New Customer")
    customer_vec = build_customer_vector(controls["customer"], feature_columns)
    customer_scaled = results["scaler"].transform(customer_vec)
    churn_proba = results["model"].predict_proba(customer_scaled)[0, 1]

    pred_col, gauge_col = st.columns([1, 2])
    with pred_col:
        if churn_proba >= 0.5:
            st.error(f"⚠️ Likely to churn\n\nProbability: **{churn_proba:.1%}**")
        else:
            st.success(f"✅ Likely to stay\n\nChurn probability: **{churn_proba:.1%}**")
    with gauge_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=churn_proba * 100,
                number={"suffix": "%"},
                title={"text": "Churn risk"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#dc2626" if churn_proba >= 0.5 else "#16a34a"},
                    "steps": [
                        {"range": [0, 50], "color": "#dcfce7"},
                        {"range": [50, 100], "color": "#fee2e2"},
                    ],
                },
            )
        )
        gauge.update_layout(height=250, margin=dict(t=40, b=10))
        st.plotly_chart(gauge, use_container_width=True)

    st.markdown("---")

    # --- Diagnostic charts ---------------------------------------------------
    st.subheader("📊 Model Diagnostics")
    row1_left, row1_right = st.columns(2)
    with row1_left:
        st.plotly_chart(plot_confusion(results["confusion"]), use_container_width=True)
    with row1_right:
        st.plotly_chart(
            plot_feature_importance(results["importance_df"]), use_container_width=True
        )

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.plotly_chart(
            plot_roc(results["fpr"], results["tpr"], results["roc_auc"]),
            use_container_width=True,
        )
    with row2_right:
        st.plotly_chart(plot_churn_distribution(clean), use_container_width=True)

    # --- Raw data preview ----------------------------------------------------
    with st.expander("🔎 Preview the cleaned dataset"):
        st.dataframe(clean.head(100), use_container_width=True)
        st.caption(
            f"Showing 100 of {len(clean):,} cleaned rows · "
            f"trained on {results['n_train']:,} / tested on {results['n_test']:,}."
        )


if __name__ == "__main__":
    main()
