import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("data/flood_data.csv")

# Clean column names
data.columns = data.columns.str.strip()

# Encode categorical columns
label_encoders = {}

for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Target
target = "risk_score"

X = data.drop(columns=[target])
y = data[target]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# XGBoost model
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

print("Model Accuracy (R2 Score):", accuracy)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/flood_model.pkl")

print("Model trained and saved successfully")