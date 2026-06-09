import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="MediPredict AI", page_icon="🧠", layout="centered")

st.markdown("""
<style>
body { background: #0f172a; color: white; }
.title  { text-align: center; font-size: 40px; font-weight: 700; }
.subtitle { text-align: center; color: #94a3b8; margin-bottom: 25px; }
.card { background: #1e293b; padding: 20px; border-radius: 12px; margin-top: 20px; }
.stButton>button {
    background: #2563eb; color: white;
    border-radius: 10px; height: 45px;
    width: 100%; border: none;
}
.stButton>button:hover { background: #1d4ed8; }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("medi_predict_model.joblib")

try:
    saved_data = load_model()
    model    = saved_data["model"]
    le       = saved_data["le"]
    symptoms = saved_data["symptoms"]
except FileNotFoundError:
    st.error("❌ Model file not found! Please run `model.py` first to train and save the model.")
    st.stop()


# ── Specialist map (covers ALL 22 diseases in the dataset) ───────────────────
specialist_map = {
    "Allergy"        : ["Allergist / Immunologist"],
    "Arthritis"      : ["Rheumatologist"],
    "Asthma"         : ["Pulmonologist"],
    "Bronchitis"     : ["Pulmonologist"],
    "Cancer"         : ["Oncologist"],
    "Cold"           : ["General Physician"],
    "Dengue"         : ["Infectious Disease Specialist"],
    "Diabetes"       : ["Endocrinologist"],
    "Eczema"         : ["Dermatologist"],
    "Flu"            : ["General Physician"],
    "Food poisoning" : ["Gastroenterologist"],
    "Gastritis"      : ["Gastroenterologist"],
    "Heart attack"   : ["Cardiologist"],
    "Hepatitis"      : ["Hepatologist / Gastroenterologist"],
    "Hypertension"   : ["Cardiologist"],
    "Kidney stones"  : ["Urologist / Nephrologist"],
    "Malaria"        : ["Infectious Disease Specialist"],
    "Migraine"       : ["Neurologist"],
    "Pneumonia"      : ["Pulmonologist"],
    "Skin infection" : ["Dermatologist"],
    "Stroke"         : ["Neurologist"],
    "Typhoid"        : ["Infectious Disease Specialist"],
}


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="title">🧠 MediPredict AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Smart Disease Prediction System</div>', unsafe_allow_html=True)

st.markdown("### 🧾 Patient Info")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 1, 120, 25)
with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])

gender_value = 1 if gender == "Male" else 0

st.markdown("### 🔍 Select Symptoms")
symptom_columns = [col for col in symptoms if col not in ["age", "gender"]]

selected_symptoms = []
cols = st.columns(3)
for i, symptom in enumerate(symptom_columns):
    clean_name = symptom.replace("_", " ").title()
    if cols[i % 3].checkbox(clean_name):
        selected_symptoms.append(symptom)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🚀 Analyze Now"):
    if not selected_symptoms:
        st.warning("⚠ Please select at least one symptom.")
    else:
        # Build input in same column order as training
        input_data = [age, gender_value] + [
            1 if col in selected_symptoms else 0
            for col in symptom_columns
        ]
        input_df = pd.DataFrame([input_data], columns=symptoms)

        # Top prediction + confidence
        probs      = model.predict_proba(input_df)[0]
        top_idx    = probs.argmax()
        confidence = probs[top_idx]

        main_disease = le.inverse_transform([top_idx])[0]
        specialists  = specialist_map.get(main_disease, ["General Physician"])

        st.markdown(f"""
        <div class="card">
            <h2>🦠 {main_disease}</h2>
            <p><b>Confidence:</b> {round(confidence * 100, 2)}%</p>
            <p><b>👨‍⚕️ Recommended Specialist:</b> {", ".join(specialists)}</p>
        </div>
        """, unsafe_allow_html=True)

        # Top 3 diseases
        top3_idx = probs.argsort()[-3:][::-1]
        st.markdown("#### 📊 Top 3 Possible Conditions")
        for idx in top3_idx:
            disease_name = le.inverse_transform([idx])[0]
            prob_pct     = round(probs[idx] * 100, 2)
            st.progress(int(prob_pct), text=f"{disease_name} — {prob_pct}%")

        st.caption("⚠️ This tool is for educational purposes only and is NOT a substitute for professional medical advice.")
