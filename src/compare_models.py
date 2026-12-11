
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "cleaned_flights.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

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

models = {
    "Linear Regression": joblib.load(
        MODEL_DIR / "flight_delay_model.pkl"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest_model.pkl"
    )
}

# Baseline: always predicts training-set average delay
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

models["Mean Baseline"] = baseline

results = []

print("\nEvaluating all models...")

for name, model in models.items():

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

report = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(report.to_string(index=False))

report_path = REPORT_DIR / "model_comparison.csv"
report.to_csv(report_path, index=False)

print("\nComparison report saved successfully!")
print("Location:", report_path)
