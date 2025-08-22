# app.py

import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and scaler
@st.cache_resource
def load_model():
    model = joblib.load('Mental1/saved_models/stacking_classifier.pkl')
    scaler = joblib.load('Mental1/saved_models/scaler.pkl')
    return model, scaler

model, scaler = load_model()

# Input fields
st.title("Student Mental Health Risk Predictor")

daily_screen_time = st.slider("Daily Screen Time (min)", 0, 1440, 300)
num_app_switches = st.slider("Number of App Switches", 0, 1000, 50)
sleep_hours = st.slider("Sleep Hours per Night", 0.0, 12.0, 7.0)
notifications = st.slider("Notification Count", 0, 500, 60)
social_media_time = st.slider("Social Media Time (min)", 0, 1440, 120)
focus_score = st.slider("Focus Score (0-100)", 0, 100, 60)
mood_score = st.slider("Mood Score (0-10)", 0, 10, 5)

# Create DataFrame in the same order as training
input_data = pd.DataFrame([[
    daily_screen_time,
    num_app_switches,
    sleep_hours,
    notifications,
    social_media_time,
    focus_score,
    mood_score
]], columns=[
    'daily_screen_time_min',
    'num_app_switches',
    'sleep_hours',
    'notification_count',
    'social_media_time_min',
    'focus_score',
    'mood_score'
])

# Scale and predict
if st.button("Predict"):
    input_scaled = scaler.transform(input_data)  # ✅ Now shape matches
    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    st.write(f"**Predicted Anxiety Level:** {pred}")
    st.bar_chart(pd.DataFrame([proba], columns=["Low", "Moderate", "High"]).T)
