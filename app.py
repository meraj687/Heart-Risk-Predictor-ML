import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 820px;}
    .hero {
        background: linear-gradient(135deg, #e63946 0%, #b5179e 100%);
        color: white; padding: 1.6rem 1.8rem; border-radius: 16px;
        margin-bottom: 1.5rem; box-shadow: 0 6px 20px rgba(230,57,70,.25);
    }
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0; opacity: .9;}
    .result {
        padding: 1.4rem; border-radius: 14px; text-align: center;
        font-size: 1.4rem; font-weight: 700; margin-top: 1rem;
    }
    .high {background: #fdecea; color: #b71c1c; border: 2px solid #e53935;}
    .low {background: #e8f5e9; color: #1b5e20; border: 2px solid #43a047;}
    div.stButton > button {
        width: 100%; background: #e63946; color: white; border: none;
        padding: .7rem; font-size: 1.1rem; font-weight: 600; border-radius: 10px;
    }
    div.stButton > button:hover {background: #b5179e; color: white;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    return (
        joblib.load("KNN_heart.pkl"),
        joblib.load("scaler.pkl"),
        joblib.load("columns.pkl"),
    )


model, scaler, expected_columns = load_artifacts()

st.markdown(
    """
    <div class="hero">
      <h1>❤️ Heart Risk Predictor</h1>
      <p>Enter your health details to estimate your risk of heart disease.</p>
      <p style="font-size:.9rem;">Created by <b>Aryaan</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Inputs ----------
with st.container(border=True):
    st.subheader("👤 Personal")
    c1, c2 = st.columns(2)
    age = c1.slider("Age", 18, 100, 40)
    sex = c2.radio("Sex", ["M", "F"], horizontal=True,
                   format_func=lambda x: "Male" if x == "M" else "Female")

with st.container(border=True):
    st.subheader("🩺 Vitals")
    c1, c2 = st.columns(2)
    resting_bp = c1.number_input("Resting BP (mm Hg)", 80, 200, 120)
    cholesterol = c2.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)
    fasting_bs = st.radio(
        "Fasting Blood Sugar > 120 mg/dL", [0, 1], horizontal=True,
        format_func=lambda x: "Yes" if x else "No",
    )

with st.container(border=True):
    st.subheader("📈 Cardiac Tests")
    c1, c2 = st.columns(2)
    chest_pain = c1.selectbox(
        "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"],
        help="ATA: Atypical Angina · NAP: Non-Anginal Pain · TA: Typical Angina · ASY: Asymptomatic",
    )
    resting_ecg = c2.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    st_slope = c1.selectbox("ST Slope", ["Up", "Flat", "Down"])
    exercise_angina = c2.radio(
        "Exercise-Induced Angina", ["Y", "N"], horizontal=True,
        format_func=lambda x: "Yes" if x == "Y" else "No", index=1,
    )
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1)

# ---------- Prediction ----------
if st.button("🔍 Predict Risk"):
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1,
    }
    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    prediction = model.predict(scaler.transform(input_df))[0]

    if prediction == 1:
        st.markdown('<div class="result high">⚠️ High Risk of Heart Disease</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="result low">✅ Low Risk of Heart Disease</div>',
                    unsafe_allow_html=True)

    with st.expander("View submitted data"):
        st.dataframe(pd.DataFrame([raw_input]).T.rename(columns={0: "Value"}))

st.caption("⚕️ For educational purposes only — not a medical diagnosis. Consult a doctor. · Made by Aryaan")
