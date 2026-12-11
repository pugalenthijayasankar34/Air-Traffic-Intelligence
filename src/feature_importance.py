
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "random_forest_model.pkl"
REPORT_DIR = PROJECT_DIR / "reports"
ASSET_DIR = PROJECT_DIR / "assets"

REPORT_DIR.mkdir(exist_ok=True)
ASSET_DIR.mkdir(exist_ok=True)

print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

# Extract trained preprocessing and regression steps
preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()
importances = regressor.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 FEATURES ==========")
print(importance_df.head(15).to_string(index=False))

# Save report
report_path = REPORT_DIR / "feature_importance.csv"
importance_df.to_csv(report_path, index=False)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest - Top 15 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

chart_path = ASSET_DIR / "feature_importance.png"
plt.savefig(chart_path, dpi=300)
plt.close()

print("\nFeature importance report saved:", report_path)
print("Chart saved:", chart_path)
