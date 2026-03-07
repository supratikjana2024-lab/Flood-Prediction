import streamlit as st
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/flood_model.pkl")

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("data/flood_data.csv")

data.columns = data.columns.str.strip()

# Encode categorical columns
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

target = "risk_score"

X = data.drop(columns=[target])
y = data[target]

# -----------------------------
# Model Accuracy
# -----------------------------
y_pred = model.predict(X)
accuracy = r2_score(y, y_pred)

# -----------------------------
# UI Title
# -----------------------------
st.title("🌧 AI Urban Flood Prediction System")

st.subheader("Model Accuracy")
st.write(f"R² Score: **{round(accuracy,3)}**")

st.subheader("Enter Environmental Data")

# -----------------------------
# Input Fields
# -----------------------------
inputs = {}

hidden_features = [
    "Land Cover",
    "Soil Type",
    "Infrastructure",
    "Flood Occurred"
]

for col in X.columns:

    if col in hidden_features:
        continue

    # Latitude & Longitude typed input
    if col in ["Latitude", "Longitude"]:

        inputs[col] = st.number_input(
            col,
            value=float(X[col].mean()),
            format="%.6f",
            key=col
        )

    # Historical Floods dropdown
    elif col == "Historical Floods":

        inputs[col] = st.selectbox(
            "Historical Floods",
            [0,1],
            key=col
        )

    # Sliders for other variables
    else:

        inputs[col] = st.slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].mean()),
            key=col
        )

# -----------------------------
# Fill Hidden Features
# -----------------------------
if "Land Cover" in X.columns:
    inputs["Land Cover"] = int(data["Land Cover"].mode()[0])

if "Soil Type" in X.columns:
    inputs["Soil Type"] = int(data["Soil Type"].mode()[0])

if "Infrastructure" in X.columns:
    inputs["Infrastructure"] = int(data["Infrastructure"].mode()[0])

if "Flood Occurred" in X.columns:
    inputs["Flood Occurred"] = int(data["Flood Occurred"].mode()[0])

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Flood Risk"):

    input_df = pd.DataFrame([inputs])[X.columns]

    prediction = model.predict(input_df)[0]

    st.subheader("Flood Risk Prediction")

    st.write(f"Flood Risk Score: **{round(prediction,2)}%**")

    if prediction > 65:
        st.error("⚠ HIGH FLOOD RISK → Open Drains Fully")

    elif prediction > 35:
        st.warning("⚠ Moderate Risk → Prepare Drain System")

    else:
        st.success("✅ Low Risk → Drain System Normal")