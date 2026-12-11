
import joblib
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "flight_delay_model.pkl"

print("Loading trained flight delay model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!\n")

flight = pd.DataFrame([{
    "Reporting_Airline": "AA",
    "Origin": "JFK",
    "Dest": "LAX",
    "Month": 6,
    "DayOfWeek": 1,
    "Scheduled_Dep_Hour": 10,
    "Distance": 2475
}])

prediction = model.predict(flight)[0]

print("========== FLIGHT DELAY PREDICTION ==========")
print("Airline: AA")
print("Origin: JFK")
print("Destination: LAX")
print("Scheduled Departure: 10 AM")
print(f"Predicted Arrival Delay: {prediction:.2f} minutes")

if prediction <= 15:
    print("Status: Low predicted delay")
elif prediction <= 60:
    print("Status: Moderate predicted delay")
else:
    print("Status: High predicted delay")
