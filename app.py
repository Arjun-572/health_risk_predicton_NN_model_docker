import streamlit as st
import numpy as np
import joblib
from tensorflow import keras

# Load the scaler and trained neural network model
scaler = joblib.load("scaler.pkl")
model = keras.models.load_model("nn_model.h5")

# Streamlit UI
st.title("🩺 Health Risk Prediction App (Neural Network)")
st.write("Answer the following questions with Yes or No:")

sleep = st.selectbox("Do you sleep well?", ["Yes", "No"])
smoking = st.selectbox("Do you smoke?", ["Yes", "No"])
alcohol = st.selectbox("Do you drink alcohol?", ["Yes", "No"])
bad_habits = st.selectbox("Do you have bad habits (junk food, late nights, etc.)?", ["Yes", "No"])
exercise = st.selectbox("Do you exercise regularly?", ["Yes", "No"])

# Encoding Yes/No to 1/0
def encode(x):
    return 1 if x == "Yes" else 0

inputs = np.array([[encode(sleep), encode(smoking), encode(alcohol), encode(bad_habits), encode(exercise)]])

# Scale input
inputs_scaled = scaler.transform(inputs)

if st.button("Predict Health Risk"):
    prediction = model.predict(inputs_scaled)[0][0]
    result = "High Risk 😟" if prediction > 0.5 else "Low Risk 😊"
    st.subheader(f"Your predicted health risk: **{result}**")
