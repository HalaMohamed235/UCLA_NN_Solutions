import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.predict_model import load_model, make_prediction

st.title("UCLA Admission Prediction")

# ---------------- INPUTS ----------------
GRE_Score = st.number_input("GRE Score", value=320)
TOEFL_Score = st.number_input("TOEFL Score", value=110)
University_Rating = st.selectbox("University Rating", [1,2,3,4,5])
SOP = st.slider("SOP Strength", 1.0, 5.0, 3.0)
LOR = st.slider("LOR Strength", 1.0, 5.0, 3.0)
CGPA = st.number_input("CGPA", value=8.5)
Research = st.radio("Research Experience", [0,1])

# ---------------- PREDICTION ----------------
if st.button("Predict Admission"):
    try:
        model, scaler, features = load_model()

        input_dict = {
            'GRE_Score': GRE_Score,
            'TOEFL_Score': TOEFL_Score,
            'SOP': SOP,
            'LOR': LOR,
            'CGPA': CGPA,

            # dummy variables
            'University_Rating_2': 1 if University_Rating == 2 else 0,
            'University_Rating_3': 1 if University_Rating == 3 else 0,
            'University_Rating_4': 1 if University_Rating == 4 else 0,
            'University_Rating_5': 1 if University_Rating == 5 else 0,

            'Research_1': 1 if Research == 1 else 0
        }

        prediction = make_prediction(model, scaler, features, input_dict)

        if prediction[0] == 1:
            st.success("High Chance of Admission")
        else:
            st.error("Low Chance of Admission")

    except Exception as e:
        st.error("Prediction failed")
        st.error(str(e))