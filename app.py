
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Framingham Heart Disease Classification",
    page_icon="❤️",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    saved_data = joblib.load("heart_disease_model.pkl")
    return saved_data["model"], saved_data["features"]


try:
    model, features = load_model()
except Exception as e:
    st.error("Model not found. Please run train_model.py first.")
    st.stop()


# Application title
st.title("❤️ Framingham Heart Disease Classification")
st.write(
    "An educational Machine Learning application "
    "that estimates the model's prediction of 10-year CHD risk."
)

st.divider()

st.subheader("Enter Patient Information")

st.info(
    "Enter the available health and lifestyle information "
    "to generate a model prediction."
)

# Default values for dataset features
defaults = {
    "male": 0,
    "age": 50,
    "education": 2,
    "currentSmoker": 0,
    "cigsPerDay": 0,
    "BPMeds": 0,
    "prevalentStroke": 0,
    "prevalentHyp": 0,
    "diabetes": 0,
    "totChol": 200,
    "sysBP": 120,
    "diaBP": 80,
    "BMI": 25,
    "heartRate": 75,
    "glucose": 80
}

binary_features = {
    "male",
    "currentSmoker",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes"
}

# Collect user input
user_inputs = {}

with st.form("prediction_form"):

    columns = st.columns(2)

    for index, feature in enumerate(features):
        with columns[index % 2]:

            label = feature.replace("_", " ").replace(
                "currentSmoker", "Current Smoker"
            ).replace(
                "cigsPerDay", "Cigarettes Per Day"
            ).replace(
                "totChol", "Total Cholesterol"
            ).replace(
                "sysBP", "Systolic Blood Pressure"
            ).replace(
                "diaBP", "Diastolic Blood Pressure"
            ).replace(
                "BPMeds", "Blood Pressure Medication"
            ).replace(
                "prevalentStroke", "Previous Stroke"
            ).replace(
                "prevalentHyp", "Hypertension"
            ).replace(
                "heartRate", "Heart Rate"
            )

            default = defaults.get(feature, 0)

            if feature in binary_features:
                user_inputs[feature] = st.selectbox(
                    label,
                    options=[0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No",
                    index=default
                )
            else:
                user_inputs[feature] = st.number_input(
                    label,
                    value=float(default),
                    step=1.0
                )

    submitted = st.form_submit_button(
        "Predict CHD Risk",
        use_container_width=True
    )


# Prediction
if submitted:

    input_df = pd.DataFrame([user_inputs], columns=features)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("Model Prediction: Higher Risk Class (CHD)")
        else:
            st.success("Model Prediction: Lower Risk Class (No CHD)")

    with col2:
        st.metric(
            "Predicted CHD Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "This probability is the model's estimate, not a clinically "
        "validated personal risk score."
    )

st.divider()

st.warning(
    "Educational project only. This application is not a medical "
    "diagnostic tool and must not be used to make healthcare decisions."
)

st.caption("Developed using Python, Scikit-learn and Streamlit.")
