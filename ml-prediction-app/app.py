"""
Titanic Passenger Survival Prediction - Interactive Streamlit Web App
---------------------------------------------------------------------
Predicts passenger survival probability in real time using a pre-trained
Random Forest Classifier serialized in model.joblib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival ML Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# File Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DATA_PATH = BASE_DIR / "data" / "titanic.csv"

EXPECTED_FEATURES: List[str] = ["Pclass", "Sex", "Age", "Fare"]
CLASS_LABELS: Dict[int, str] = {
    1: "1st Class — Upper Deck",
    2: "2nd Class — Middle Deck",
    3: "3rd Class — Lower Deck",
}

# ---------------------------------------------------------------------------
# Clean White & Navy-Blue Theme Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #0F2744;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] * {
            color: #F8FAFC !important;
        }
        [data-testid="stSidebar"] .stRadio label {
            color: #E2E8F0 !important;
        }
        .main-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            color: #0F2744;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
        }
        .main-header p {
            color: #475569;
            font-size: 0.98rem;
            margin: 0;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.5rem;
            margin-bottom: 1.25rem;
        }
        .result-banner-survived {
            background-color: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .result-banner-not-survived {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .result-title-survived {
            color: #166534;
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .result-title-not-survived {
            color: #991B1B;
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0F2744;
            border-color: #0F2744;
            color: #FFFFFF;
            font-weight: 600;
            padding: 0.65rem 1.25rem;
            border-radius: 8px;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1E3A5F;
            border-color: #1E3A5F;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders with Graceful Error Handling
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model_artifact(model_path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load the serialized Joblib model artifact once and cache it."""
    if not model_path.exists():
        return None, (
            f"Trained model file not found at '{model_path.name}'. "
            "Run `python train_model.py` in the project directory to generate it."
        )

    try:
        loaded = joblib.load(model_path)
    except Exception as exc:
        return None, (
            f"Unable to load '{model_path.name}'. Ensure scikit-learn and joblib "
            f"versions match requirements.txt. Details: {exc}"
        )

    if not isinstance(loaded, dict) or "model" not in loaded or "feature_names" not in loaded:
        return None, (
            f"Invalid artifact structure in '{model_path.name}'. "
            "Re-run `python train_model.py` to regenerate a valid model bundle."
        )

    if list(loaded["feature_names"]) != EXPECTED_FEATURES:
        return None, (
            f"Feature order mismatch in '{model_path.name}': expected {EXPECTED_FEATURES}, "
            f"found {loaded['feature_names']}."
        )

    return loaded, None


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load the Titanic CSV dataset for exploration and baseline statistics."""
    if not csv_path.exists():
        return None, f"Dataset file not found at '{csv_path}'."

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return None, f"Unable to parse dataset '{csv_path.name}': {exc}"

    if df.empty:
        return None, "Dataset CSV is empty."

    return df, None


# ---------------------------------------------------------------------------
# Input Validation & Prediction Helpers
# ---------------------------------------------------------------------------
def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> Optional[str]:
    """Validate passenger input ranges before inference."""
    if pclass not in (1, 2, 3):
        return "Passenger class must be 1, 2, or 3."
    if sex not in ("Female", "Male"):
        return "Gender must be either Female or Male."
    if not (0.0 <= age <= 100.0):
        return "Age must be between 0 and 100 years."
    if not (0.0 <= fare <= 600.0):
        return "Ticket fare must be between £0 and £600."
    return None


def build_feature_dataframe(
    pclass: int,
    sex_label: str,
    age: float,
    fare: float,
    artifact: Dict[str, Any],
) -> pd.DataFrame:
    """Convert raw user inputs into a DataFrame matching exact training column order."""
    sex_mapping = artifact.get("sex_mapping", {"female": 0, "male": 1})
    sex_key = sex_label.strip().lower()
    if sex_key not in sex_mapping:
        raise ValueError(f"Unsupported gender value '{sex_label}'.")

    feature_names: List[str] = list(artifact["feature_names"])
    row = {
        "Pclass": int(pclass),
        "Sex": int(sex_mapping[sex_key]),
        "Age": float(age),
        "Fare": float(fare),
    }

    # Preserve exact feature order used during training
    return pd.DataFrame([[row[col] for col in feature_names]], columns=feature_names)


def generate_explanation(
    pclass: int,
    sex_label: str,
    age: float,
    fare: float,
    survival_prob: float,
) -> str:
    """Create a plain-language explanation of the factors driving the prediction."""
    factors: List[str] = []

    if sex_label == "Female":
        factors.append(
            "being female substantially increased survival odds under the 'women and children first' evacuation protocol"
        )
    else:
        factors.append(
            "being an adult male passenger historically lowered evacuation priority during lifeboat boarding"
        )

    if pclass == 1:
        factors.append("1st Class cabins were closest to the boat deck with faster lifeboat access")
    elif pclass == 2:
        factors.append("2nd Class passengers experienced moderate survival rates relative to 1st and 3rd Class")
    else:
        factors.append("3rd Class berths were located deeper in the hull with restricted deck access")

    if age < 12:
        factors.append("young age (child passenger) acted as a positive survival factor")
    elif age >= 60:
        factors.append("older age reduced physical mobility during evacuation")

    if fare >= 50:
        factors.append(f"a higher ticket fare (£{fare:.2f}) correlates with upper-deck accommodations")
    elif fare < 15:
        factors.append(f"a lower ticket fare (£{fare:.2f}) aligns with lower-deck accommodations")

    summary = (
        f"The Random Forest model estimates a **{survival_prob * 100:.1f}%** probability of survival. "
        f"Key drivers for this profile: {'; '.join(factors)}."
    )
    return summary


def render_probability_chart(survival_prob: float, non_survival_prob: float) -> plt.Figure:
    """Render a clean navy-and-slate Matplotlib horizontal probability bar chart."""
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    labels = ["Did Not Survive", "Survived"]
    values = [non_survival_prob * 100.0, survival_prob * 100.0]
    colors = ["#94A3B8", "#0F2744"]

    bars = ax.barh(labels, values, color=colors, height=0.52, edgecolor="none")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Probability (%)", fontsize=10, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#1E293B", labelsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#0F2744",
        )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Titanic ML Studio")
    st.caption("Random Forest Classification · Streamlit Dashboard")
    st.divider()
    page = st.radio(
        "Navigation",
        options=["Prediction Dashboard", "Dataset & Model Insights", "Deployment Guide"],
        index=0,
    )
    st.divider()
    st.markdown("**Model Features**")
    st.markdown("1. `Pclass` (Ticket Class)\n2. `Sex` (Gender)\n3. `Age` (Years)\n4. `Fare` (British Pounds)")


# ---------------------------------------------------------------------------
# Load Model & Dataset
# ---------------------------------------------------------------------------
artifact, model_error = load_model_artifact(MODEL_PATH)
dataset_df, dataset_error = load_dataset(DATA_PATH)

st.markdown(
    """
    <div class="main-header">
        <h1>Titanic Passenger Survival Predictor</h1>
        <p>Interactive Machine Learning web application powered by Scikit-learn Random Forest classification and Joblib serialization.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Page 1: Prediction Dashboard
# ---------------------------------------------------------------------------
if page == "Prediction Dashboard":
    if model_error:
        st.error(model_error)
        st.info("Quick fix: Open your terminal in `ml-prediction-app/` and run `python train_model.py`.")
        st.stop()

    col_input, col_output = st.columns([1.0, 1.35], gap="large")

    with col_input:
        st.subheader("Passenger Profile")
        st.caption("Enter passenger details below and click Predict Survival.")

        pclass = st.selectbox(
            "Passenger Class (Pclass)",
            options=[1, 2, 3],
            index=0,
            format_func=lambda c: CLASS_LABELS[c],
            help="1st Class represents upper-deck luxury cabins; 3rd Class represents lower-deck berths.",
        )

        sex_label = st.radio(
            "Gender (Sex)",
            options=["Female", "Male"],
            index=0,
            horizontal=True,
        )

        age = st.slider(
            "Age (Years)",
            min_value=0.5,
            max_value=80.0,
            value=29.0,
            step=0.5,
        )

        fare = st.slider(
            "Ticket Fare (£ GBP)",
            min_value=0.0,
            max_value=515.0,
            value=32.2,
            step=0.5,
        )

        predict_clicked = st.button(
            "Predict Survival",
            type="primary",
            use_container_width=True,
        )

    with col_output:
        st.subheader("Prediction Results")

        if predict_clicked or "last_prediction" not in st.session_state:
            validation_err = validate_inputs(pclass, sex_label, age, fare)
            if validation_err:
                st.error(validation_err)
            else:
                try:
                    input_df = build_feature_dataframe(pclass, sex_label, age, fare, artifact)
                    model = artifact["model"]
                    pred_class = int(model.predict(input_df)[0])
                    proba = model.predict_proba(input_df)[0]
                    non_survival_prob = float(proba[0])
                    survival_prob = float(proba[1])

                    st.session_state["last_prediction"] = {
                        "pred_class": pred_class,
                        "survival_prob": survival_prob,
                        "non_survival_prob": non_survival_prob,
                        "pclass": pclass,
                        "sex": sex_label,
                        "age": age,
                        "fare": fare,
                    }
                except Exception as exc:
                    st.error(f"Prediction failed due to an unexpected model error: {exc}")

        result = st.session_state.get("last_prediction")
        if result:
            is_survived = result["pred_class"] == 1
            if is_survived:
                st.markdown(
                    """
                    <div class="result-banner-survived">
                        <p class="result-title-survived">Outcome: Likely Survived</p>
                        <p style="margin:0; color:#15803D;">The passenger profile aligns with historical survival patterns.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-banner-not-survived">
                        <p class="result-title-not-survived">Outcome: Likely Did Not Survive</p>
                        <p style="margin:0; color:#B91C1C;">The passenger profile aligns with non-survival historical patterns.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", "Survived (1)" if is_survived else "Did Not Survive (0)")
            m2.metric("Survival Probability", f"{result['survival_prob'] * 100:.1f}%")
            m3.metric("Non-Survival Probability", f"{result['non_survival_prob'] * 100:.1f}%")

            st.markdown("#### Probability Distribution")
            fig = render_probability_chart(result["survival_prob"], result["non_survival_prob"])
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("#### Model Interpretation")
            st.info(
                generate_explanation(
                    result["pclass"],
                    result["sex"],
                    result["age"],
                    result["fare"],
                    result["survival_prob"],
                )
            )

# ---------------------------------------------------------------------------
# Page 2: Dataset & Model Insights
# ---------------------------------------------------------------------------
elif page == "Dataset & Model Insights":
    if artifact:
        metrics = artifact.get("metrics", {})
        st.subheader("Model Evaluation Metrics (20% Stratified Holdout)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{metrics.get('accuracy', 0.0) * 100:.1f}%")
        k2.metric("Precision", f"{metrics.get('precision', 0.0) * 100:.1f}%")
        k3.metric("Recall", f"{metrics.get('recall', 0.0) * 100:.1f}%")
        k4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}")

        st.divider()
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("#### Feature Importances")
            importances = artifact.get("feature_importances", {})
            imp_df = pd.DataFrame(
                [{"Feature": k, "Importance (%)": round(v * 100, 2)} for k, v in importances.items()]
            ).sort_values("Importance (%)", ascending=False)
            st.dataframe(imp_df, use_container_width=True, hide_index=True)

        with c2:
            st.markdown("#### Confusion Matrix")
            cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: Did Not Survive", "Actual: Survived"],
                columns=["Predicted: Did Not Survive", "Predicted: Survived"],
            )
            st.dataframe(cm_df, use_container_width=True)
    else:
        st.warning(model_error)

    st.divider()
    st.subheader("Titanic Dataset Preview")
    if dataset_error:
        st.warning(dataset_error)
    elif dataset_df is not None:
        st.caption(f"Showing first 15 rows of {len(dataset_df)} total passenger records.")
        st.dataframe(dataset_df[["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "Fare"]].head(15), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Page 3: Deployment Guide
# ---------------------------------------------------------------------------
else:
    st.subheader("Streamlit Community Cloud Deployment Checklist")
    st.markdown(
        """
        1. **Train the model locally**:
           ```bash
           python train_model.py
           ```
        2. **Test the app locally**:
           ```bash
           streamlit run app.py
           ```
        3. **Push to GitHub** (`app.py`, `train_model.py`, `model.joblib`, `requirements.txt`, `data/titanic.csv`, `README.md`).
        4. **Deploy on Streamlit Community Cloud** at `share.streamlit.io` by selecting your repository, branch `main`, and main file path `app.py`.
        """
    )
