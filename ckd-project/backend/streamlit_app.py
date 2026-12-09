
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from features import FEATURES, FEATURE_NAMES, CATEGORY_MAPS


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CKD Risk Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# PATH CONFIGURATION
# =====================================================

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "model" / "xgb_model.joblib"


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# =====================================================
# PROFESSIONAL LIGHT THEME
# =====================================================

st.markdown("""
<style>

/* Overall background */
.stApp {
    background-color: #F2F6FC;
    color: #24364B;
}

/* Main container */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #173B63 !important;
    font-weight: 700 !important;
}

/* Normal text */
.stApp p,
.stApp label,
.stApp .stMarkdown,
.stApp [data-testid="stWidgetLabel"] {
    color: #34495E !important;
}

/* Hero section */
.hero {
    background: linear-gradient(
        120deg,
        #153B63,
        #2476B9
    );
    padding: 35px 25px;
    border-radius: 16px;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 34px;
    margin-bottom: 10px;
}

.hero p {
    color: #EAF4FF !important;
    font-size: 16px;
    margin-bottom: 0;
}

/* Information banner */
.info-banner {
    background-color: #E1EFFB;
    border-left: 5px solid #2476B9;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 25px;
    color: #173B63 !important;
    font-size: 15px;
}

/* Form container */
div[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 22px;
    border: 1px solid #D8E3EF;
    border-radius: 14px;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #24364B !important;
    border: 1px solid #B8CADD !important;
    border-radius: 8px !important;
}

/* Placeholder */
.stTextInput input::placeholder {
    color: #8494A7 !important;
    opacity: 1 !important;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #24364B !important;
    border: 1px solid #B8CADD !important;
}

/* Selected dropdown text */
.stSelectbox div[data-baseweb="select"] span {
    color: #24364B !important;
}

/* Dropdown options */
div[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #1769AA !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 11px 22px !important;
    transition: 0.2s;
}

/* Button hover */
.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #104C80 !important;
    color: #FFFFFF !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E3EF;
    border-radius: 12px;
    padding: 18px;
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #52677E !important;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #1769AA !important;
    font-weight: 700 !important;
}

/* Result card */
.result-card {
    background-color: #FFFFFF;
    border: 1px solid #D8E3EF;
    border-radius: 14px;
    padding: 22px;
    margin-top: 20px;
}

/* Section divider */
hr {
    border-color: #D8E3EF !important;
}

/* Alert boxes */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #2476B9 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #718096 !important;
    font-size: 13px;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HERO SECTION
# =====================================================


# =====================================================
# HERO SECTION
# =====================================================

st.html("""
<div class="hero">
<h1>🩺 CKD Risk Prediction System</h1>
<p>AI-Powered Chronic Kidney Disease Risk Screening</p>
<p>Using XGBoost Machine Learning</p>
</div>
""")



# =====================================================
# CHECK MODEL
# =====================================================

if model is None:

    st.error(
        "Trained model not found. "
        "Please check model/xgb_model.joblib."
    )

    st.stop()


# =====================================================
# PATIENT INPUT FORM
# =====================================================

st.markdown("## 📋 Patient Information")

st.caption(
    "Fill in the available medical details. "
    "At least 3 fields are required."
)


# Group features based on features.py
GROUPS = [
    "Patient",
    "Urine tests",
    "Blood & chemistry"
]


payload = {}


with st.form("ckd_prediction_form"):

    for group in GROUPS:

        group_features = [
            f for f in FEATURES
            if f["group"] == group
        ]

        st.markdown(f"### {group}")

        columns = st.columns(2)

        for index, feature in enumerate(group_features):

            name = feature["name"]
            label = feature["label"]

            with columns[index % 2]:

                if feature["type"] == "number":

                    value = st.text_input(
                        label=(
                            f"{label} "
                            f"({feature['unit']})"
                            if feature["unit"]
                            else label
                        ),
                        placeholder="Enter value (optional)",
                        key=f"input_{name}"
                    )

                    payload[name] = value

                else:

                    options = [
                        "Not provided"
                    ] + feature["options"]

                    value = st.selectbox(
                        label=label,
                        options=options,
                        key=f"input_{name}"
                    )

                    payload[name] = (
                        None
                        if value == "Not provided"
                        else value
                    )

        st.divider()

    submit = st.form_submit_button(
        "🔍 Predict CKD Risk",
        use_container_width=True
    )


# =====================================================
# PREDICTION PROCESS
# =====================================================

if submit:

    row = {}
    provided = []

    errors = []

    for feature in FEATURES:

        name = feature["name"]
        value = payload.get(name)

        # Check empty fields
        if value is None or str(value).strip() == "":

            row[name] = np.nan
            continue

        # Numeric features
        if feature["type"] == "number":

            try:

                number = float(value)

                if not np.isfinite(number):
                    raise ValueError

            except (ValueError, TypeError):

                errors.append(
                    f"{feature['label']} must be a valid number."
                )

                continue

            minimum = feature["min"]
            maximum = feature["max"]

            if (
                minimum is not None
                and number < minimum
            ) or (
                maximum is not None
                and number > maximum
            ):

                errors.append(
                    f"{feature['label']} must be between "
                    f"{minimum} and {maximum}."
                )

                continue

            row[name] = number

        # Categorical features
        else:

            category = str(value).strip().lower()

            if category not in CATEGORY_MAPS[name]:

                errors.append(
                    f"Invalid value for {feature['label']}."
                )

                continue

            row[name] = CATEGORY_MAPS[name][category]

        provided.append(name)

    # Display validation errors
    if errors:

        for error in errors:
            st.error(error)

    elif len(provided) < 3:

        st.warning(
            "Please enter at least 3 patient details "
            "before making a prediction."
        )

    else:

        try:

            # Create DataFrame
            input_df = pd.DataFrame(
                [row],
                columns=FEATURE_NAMES
            )

            # Get prediction probability
            probability = float(
                model.predict_proba(input_df)[0][1]
            )

            # Determine prediction
            prediction = (
                "CKD"
                if probability >= 0.5
                else "Not CKD"
            )

            # Determine risk level
            if probability < 0.30:

                risk_level = "Low"
                risk_color = "#238B57"

            elif probability < 0.70:

                risk_level = "Moderate"
                risk_color = "#D18A00"

            else:

                risk_level = "High"
                risk_color = "#D64545"

            percentage = probability * 100

            # =================================================
            # DISPLAY RESULTS
            # =================================================

            st.divider()

            st.markdown("## 📊 Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Prediction",
                    prediction
                )

            with col2:

                st.metric(
                    "Risk Level",
                    risk_level
                )

            with col3:

                st.metric(
                    "Fields Used",
                    f"{len(provided)} / 24"
                )

            # Risk result
            st.markdown(
                f"""
                <div class="result-card">

                    <h3>CKD Risk Probability</h3>

                    <h1 style="
                        color: {risk_color};
                        font-size: 38px;
                    ">
                        {percentage:.2f}%
                    </h1>

                    <div style="
                        background-color: #E5EBF2;
                        height: 14px;
                        border-radius: 10px;
                        overflow: hidden;
                    ">

                        <div style="
                            background-color: {risk_color};
                            width: {percentage:.2f}%;
                            height: 14px;
                            border-radius: 10px;
                        "></div>

                    </div>

                    <h3 style="
                        color: {risk_color};
                        margin-top: 18px;
                    ">
                        {risk_level} Risk
                    </h3>

                </div>
                """,
                unsafe_allow_html=True
            )

            # =================================================
            # FEATURE EXPLANATION
            # =================================================

            st.markdown("## 🔎 Important Contributing Factors")

            factors = []

            try:

                contributions = model.get_booster().predict(
                    xgb.DMatrix(input_df),
                    pred_contribs=True
                )[0][:-1]

                labels = {
                    f["name"]: f["label"]
                    for f in FEATURES
                }

                ranked = sorted(
                    zip(FEATURE_NAMES, contributions),
                    key=lambda item: -abs(item[1])
                )

                for name, contribution in ranked:

                    if (
                        name in provided
                        and abs(contribution) > 1e-6
                    ):

                        factors.append({

                            "Feature": labels[name],

                            "Effect": (
                                "Raises model score"
                                if contribution > 0
                                else "Lowers model score"
                            ),

                            "Contribution": round(
                                float(contribution), 4
                            )

                        })

                    if len(factors) == 5:
                        break

            except Exception as e:

                st.info(
                    "Feature explanations are unavailable "
                    "for this prediction."
                )

            if factors:

                factors_df = pd.DataFrame(factors)

                st.dataframe(
                    factors_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No significant feature contributions found."
                )

            # =================================================
            # RISK INTERPRETATION
            # =================================================

            st.markdown("## 💡 Risk Interpretation")

            if risk_level == "Low":

                st.success(
                    "The model estimates a lower CKD probability. "
                    "Continue regular health monitoring."
                )

            elif risk_level == "Moderate":

                st.warning(
                    "The model estimates a moderate CKD probability. "
                    "Further clinical evaluation may be appropriate."
                )

            else:

                st.error(
                    "The model estimates a higher CKD probability. "
                    "Please seek medical evaluation from a qualified "
                    "healthcare professional."
                )

            st.caption(
                "Note: This is an experimental machine learning "
                "screening estimate, not a medical diagnosis. "
                "Actual CKD diagnosis requires clinical assessment "
                "and appropriate laboratory tests."
            )

        except Exception as e:

            st.error(
                "Prediction failed. Please check the model "
                "and input data."
            )

            st.exception(e)


# =====================================================
# FOOTER
# =====================================================


# ---------------- FOOTER ----------------

st.markdown("""
<div style="
    background: linear-gradient(135deg, #163b65, #2878a8);
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    color: #ffffff;
    margin-top: 35px;
">
    <h4 style="color: #ffffff; margin-bottom: 8px;">
        CKD Risk Prediction System
    </h4>
    <p style="color: #eaf4ff; margin: 5px;">
        AI & Machine Learning Project
    </p>
    <hr style="border-color: #ffffff55;">
    <p style="color: #eaf4ff; margin: 5px;">
        Powered by Python, Streamlit and XGBoost
    </p>
</div>
""", unsafe_allow_html=True)
