
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "data" / "flights.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "cleaned_flights.csv"

print("Loading flight dataset...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original Dataset:", df.shape)

# Select required columns
required_columns = [
    "Reporting_Airline",
    "Origin",
    "Dest",
    "Month",
    "DayOfWeek",
    "CRSDepTime",
    "Distance",
    "Cancelled",
    "Diverted",
    "ArrDelayMinutes"
]

df = df[required_columns].copy()

# Remove cancelled and diverted flights
df = df[
    (df["Cancelled"] == 0) &
    (df["Diverted"] == 0)
].copy()

# Convert numeric columns
numeric_columns = [
    "Month",
    "DayOfWeek",
    "CRSDepTime",
    "Distance",
    "ArrDelayMinutes"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with missing important values
df = df.dropna()

# Convert scheduled departure time into hours and minutes
df["Scheduled_Dep_Hour"] = (
    df["CRSDepTime"] // 100
)

# Remove invalid departure times
df = df[
    df["Scheduled_Dep_Hour"].between(0, 23) &
    df["CRSDepTime"].between(0, 2359) &
    ((df["CRSDepTime"] % 100) < 60)
].copy()

# Keep final ML columns
final_columns = [
    "Reporting_Airline",
    "Origin",
    "Dest",
    "Month",
    "DayOfWeek",
    "Scheduled_Dep_Hour",
    "Distance",
    "ArrDelayMinutes"
]

df = df[final_columns]

# Remove duplicate records
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nFirst 5 Records:")
print(df.head())

print("\nSaved to:", OUTPUT_FILE)
