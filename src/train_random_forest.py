
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "cleaned_flights.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

print("Loading flight dataset...")

df = pd.read_csv(DATA_PATH)

features = [
    "Reporting_Airline",
    "Origin",
    "Dest",
    "Month",
    "DayOfWeek",
    "Scheduled_Dep_Hour",
    "Distance"
]

X = df[features]
y = df["ArrDelayMinutes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Use a reproducible sample to keep training manageable
X_train_sample = X_train.sample(
    n=min(80000, len(X_train)),
    random_state=42
)
y_train_sample = y_train.loc[X_train_sample.index]

print("Training records:", len(X_train_sample))
print("Testing records:", len(X_test))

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

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=20
            ),
            categorical_features
        ),
        ("numerical", "passthrough", numerical_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=18,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

print("\nTraining Random Forest Model...")
model.fit(X_train_sample, y_train_sample)

print("Training completed!")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n========== RANDOM FOREST EVALUATION ==========")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

model_path = MODEL_DIR / "random_forest_model.pkl"

joblib.dump(model, model_path)

print("\nRandom Forest Model saved successfully!")
print("Location:", model_path)
