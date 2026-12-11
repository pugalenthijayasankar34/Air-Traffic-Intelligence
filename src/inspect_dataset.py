
import pandas as pd
from pathlib import Path

# Get project folder location
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATASET_PATH = PROJECT_DIR / "data" / "flights.csv"

# Check whether dataset exists
if not DATASET_PATH.exists():
    print("ERROR: flights.csv not found!")
else:
    # Load dataset
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    print("\n========== FLIGHT DATASET ==========")

    # Dataset size
    print("\nDataset Shape:")
    print(df.shape)

    # Column names
    print("\nDataset Columns:")
    print(df.columns.tolist())

    # First 5 records
    print("\nFirst 5 Flight Records:")
    print(df.head())

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDataset Loaded Successfully!")
