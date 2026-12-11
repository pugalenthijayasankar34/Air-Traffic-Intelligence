
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "cleaned_flights.csv"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("Loading cleaned flight dataset...")

df = pd.read_csv(DATA_PATH)

# Features and target
X = df[
    [
        "Reporting_Airline",
        "Origin",
        "Dest",
        "Month",
        "DayOfWeek",
        "Scheduled_Dep_Hour",
        "Distance"
    ]
]

y = df["ArrDelayMinutes"]

# Identify categorical and numerical columns
categorical_features = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

numerical_features = [
    "Month",
    "DayOfWeek",
    "Scheduled_Dep_Hour",
    "Distance"
]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain-Test Split Completed!")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Create Machine Learning Pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# Train model
print("\nTraining Linear Regression Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# Save trained model
model_path = MODEL_DIR / "flight_delay_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)
