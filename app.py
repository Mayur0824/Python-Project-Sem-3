import streamlit as st
import pandas as pd
import joblib
import os
import uuid
from datetime import datetime

# Load model and encoders
model = joblib.load("pet_disease_model (1).pkl")
symptom_encoders = joblib.load("symptom_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# Ensure folders exist
os.makedirs("data/images", exist_ok=True)
os.makedirs("data/cases_json", exist_ok=True)
os.makedirs("data", exist_ok=True)

st.title("🐶 Pet Health Assistant - Vet AI")

# Symptom Selection via Static Selectboxes
symptoms = {}
symptoms["eating_behavior"] = st.selectbox(
    "How is your dog’s eating behavior?",
    ["normal", "less", "not eating", "overeating"]
)
symptoms["water_intake"] = st.selectbox(
    "How much water is your dog drinking?",
    ["normal", "more", "less"]
)
symptoms["bad_smell"] = st.selectbox(
    "Describe any unusual smells:",
    ["none", "mouth", "body", "urine"]
)
symptoms["vomiting"] = st.selectbox(
    "Has your dog vomited?",
    ["no", "once", "frequent", "after eating"]
)
symptoms["stool_condition"] = st.selectbox(
    "Describe the dog’s poop condition:",
    ["normal", "diarrhea", "hard", "none", "bloody"]
)
symptoms["stomach_state"] = st.selectbox(
    "Dog’s stomach shape or feel:",
    ["normal", "bloated", "tight", "gurgling"]
)
symptoms["mouth_injury"] = st.selectbox(
    "Any issues in the mouth or tongue?",
    ["no", "yes", "bleeding", "ulcer", "swelling", "sore", "cut", "painful"]
)
symptoms["ingestion_history"] = st.selectbox(
    "Has your dog eaten bones or strange objects?",
    ["no", "bones", "plastic", "cloth", "unknown"]
)

# Conditional Follow-ups
if "follow_ups" not in st.session_state:
    st.session_state.follow_ups = {}

if symptoms.get("mouth_injury") in ["yes", "bleeding", "ulcer", "swelling", "sore", "cut", "painful"]:
    st.session_state.follow_ups["mouth_detail"] = st.selectbox(
        "How severe is the mouth issue?",
        ["mild", "moderate", "severe"]
    )
    if st.session_state.follow_ups.get("mouth_detail") == "severe":
        st.session_state.follow_ups["vet_visit"] = st.selectbox(
            "Has a vet been consulted?",
            ["no", "yes", "planned"]
        )

# Image Upload
uploaded_image = st.file_uploader(
    "📸 Upload an image of the affected area (optional)", 
    type=["jpg", "png", "jpeg"]
)

# Consent
consent = st.checkbox(
    "✅ I allow this case to be saved (anonymously) to help improve the AI model."
)

# Show Summary
if st.button("Show Summary"):
    st.write("### Your Inputs:")
    for symptom, answer in symptoms.items():
        st.write(f"{symptom.replace('_', ' ').title()}: {answer}")
    for follow_up, answer in st.session_state.follow_ups.items():
        st.write(f"{follow_up.replace('_', ' ').title()}: {answer}")

# Predict
if st.button("Predict Health Issue"):
    try:
        input_df = pd.DataFrame([symptoms])
        for col in input_df.columns:
            input_df[col] = symptom_encoders[col].transform(input_df[col])
    except Exception as e:
        st.error(f"Encoding Error: {e}")
        st.stop()

    prediction = model.predict(input_df)[0]
    confidence = max(model.predict_proba(input_df)[0]) * 100
    diagnosis = target_encoder.inverse_transform([prediction])[0]

    st.success(f"🩺 **Diagnosis:** {diagnosis}")
    st.info(f"📊 **Confidence:** {confidence:.2f}%")

    if consent:
        case_id = f"CASE-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        image_path = ""
        if uploaded_image:
            image_path = f"data/images/{case_id}.jpg"
            with open(image_path, "wb") as f:
                f.write(uploaded_image.read())

        case_data = {
            "case_id": case_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symptoms": symptoms,
            "image_path": image_path,
            "predicted_diagnosis": diagnosis,
            "confidence_score": f"{confidence:.2f}%"
        }

        with open(f"data/cases_json/{case_id}.json", "w") as f:
            import json
            json.dump(case_data, f, indent=2)

        csv_path = "data/cases.csv"
        case_row = pd.DataFrame([{
            **symptoms,
            "case_id": case_id,
            "image_path": image_path,
            "predicted_diagnosis": diagnosis,
            "confidence_score": f"{confidence:.2f}%"
        }])
        if os.path.exists(csv_path):
            case_row.to_csv(csv_path, mode="a", header=False, index=False)
        else:
            case_row.to_csv(csv_path, index=False)

        st.success("✅ Case saved successfully with consent.")
    else:
        st.warning("Case not saved — consent not given.")
