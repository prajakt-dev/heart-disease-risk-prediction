"""Streamlit demo:  streamlit run app.py"""
from pathlib import Path
import sys
import joblib, pandas as pd, streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from pipeline import AGE_ORDER, HEALTH_ORDER  # noqa: E402

st.set_page_config(page_title="Heart Disease Risk Screener", page_icon="❤️", layout="centered")


@st.cache_resource
def load_artifact():
    return joblib.load(Path(__file__).parent / "models" / "heart_risk_model.joblib")


art = load_artifact()
model, threshold = art["model"], art["threshold"]

st.title("❤️ Heart Disease Risk Screener")
st.caption("Educational demo trained on the CDC BRFSS 2020 survey. **Not a medical device and not a diagnosis.**")

with st.form("inputs"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.selectbox("Age group", AGE_ORDER, index=7)
        sex = st.selectbox("Sex", ["Female", "Male"])
        race = st.selectbox("Race", ["White", "Black", "Asian", "Hispanic",
                                     "American Indian/Alaskan Native", "Other"])
        bmi = st.number_input("BMI", 12.0, 95.0, 27.0, 0.1)
        sleep = st.slider("Sleep (hours/night)", 1, 24, 7)
        gen = st.selectbox("General health", HEALTH_ORDER, index=2)
        diabetic = st.selectbox("Diabetic", ["No", "No, borderline diabetes", "Yes", "Yes (during pregnancy)"])
    with c2:
        phys = st.slider("Days physical health not good (last 30)", 0, 30, 0)
        ment = st.slider("Days mental health not good (last 30)", 0, 30, 0)
        smoking = st.checkbox("Smoked 100+ cigarettes in life")
        alcohol = st.checkbox("Heavy alcohol drinking")
        stroke = st.checkbox("Ever had a stroke")
        diffw = st.checkbox("Serious difficulty walking")
        active = st.checkbox("Physically active in last 30 days", value=True)
        asthma = st.checkbox("Asthma")
        kidney = st.checkbox("Kidney disease")
        skin = st.checkbox("Skin cancer")
    go = st.form_submit_button("Estimate risk")

yn = lambda b: "Yes" if b else "No"
if go:
    row = pd.DataFrame([{
        "BMI": bmi, "PhysicalHealth": phys, "MentalHealth": ment, "SleepTime": sleep,
        "Smoking": yn(smoking), "AlcoholDrinking": yn(alcohol), "Stroke": yn(stroke),
        "DiffWalking": yn(diffw), "PhysicalActivity": yn(active), "Asthma": yn(asthma),
        "KidneyDisease": yn(kidney), "SkinCancer": yn(skin), "AgeCategory": age,
        "GenHealth": gen, "Sex": sex, "Race": race, "Diabetic": diabetic}])[art["features"]]
    p = float(model.predict_proba(row)[0, 1])
    st.metric("Estimated probability (survey-population basis)", f"{p:.1%}", help="Average prevalence in the data is about 9%.")
    st.progress(min(p / 0.5, 1.0))
    if p >= threshold:
        st.warning(f"Above the screening threshold ({threshold:.0%}): this profile resembles people in the survey "
                   "who reported heart disease. A clinician is the right place to check further.")
    else:
        st.success(f"Below the screening threshold ({threshold:.0%}).")
    st.caption("The threshold is tuned to catch ~79% of true cases, which means many flagged people will not have heart disease.")
