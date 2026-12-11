
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "random_forest_model.pkl"

st.set_page_config(
    page_title="Air Traffic Prediction",
    page_icon="✈️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("✈️ Predictive Air Traffic Delay Analysis")
st.write(
    "Predict estimated flight arrival delays using historical flight data."
)

st.divider()

st.subheader("Flight Information")

col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox(
        "Select Airline",
        ["AA", "DL", "UA", "WN", "AS", "B6", "9E"]
    )

    origin = st.text_input("Origin Airport Code", "JFK").upper().strip()

    month = st.selectbox(
        "Select Month",
        list(range(1, 13))
    )

    departure_hour = st.slider(
        "Scheduled Departure Hour",
        0, 23, 10
    )

with col2:
    destination = st.text_input(
        "Destination Airport Code", "LAX"
    ).upper().strip()

    day = st.selectbox(
        "Day of Week (1 = Monday, 7 = Sunday)",
        list(range(1, 8))
    )

    distance = st.number_input(
        "Flight Distance (miles)",
        min_value=1,
        max_value=10000,
        value=2475
    )

st.divider()

if st.button("Predict Flight Delay", type="primary"):

    if not origin or not destination:
        st.error("Please enter valid airport codes.")

    elif origin == destination:
        st.error("Origin and destination must be different.")

    else:
        flight = pd.DataFrame([{
            "Reporting_Airline": airline,
            "Origin": origin,
            "Dest": destination,
            "Month": month,
            "DayOfWeek": day,
            "Scheduled_Dep_Hour": departure_hour,
            "Distance": distance
        }])

        prediction = float(model.predict(flight)[0])

        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Predicted Arrival Delay",
                f"{prediction:.2f} minutes"
            )

        with c2:
            if prediction <= 15:
                status = "Low"
            elif prediction <= 60:
                status = "Moderate"
            else:
                status = "High"

            st.metric("Predicted Delay Level", status)

        st.info(
            "This is an experimental prediction based on "
            "historical January 2023 flight data. It is not a live "
            "air traffic or real-time flight prediction."
        )



# ==========================================
# HISTORICAL FLIGHT ANALYTICS
# ==========================================

st.divider()
st.header("📊 Historical Flight Analytics")

@st.cache_data
def load_analytics_data():
    data_path = PROJECT_DIR / "data" / "cleaned_flights.csv"
    return pd.read_csv(data_path)

analytics_df = load_analytics_data()

st.caption(
    "Analysis based on historical January 2023 flight records."
)

# Key Performance Indicators
metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric("Total Flights", f"{len(analytics_df):,}")

with metric2:
    st.metric(
        "Average Arrival Delay",
        f"{analytics_df['ArrDelayMinutes'].mean():.2f} min"
    )

with metric3:
    delayed_flights = (
        analytics_df["ArrDelayMinutes"] > 15
    ).sum()

    st.metric(
        "Flights Delayed Over 15 Min",
        f"{delayed_flights:,}"
    )

# Average delay by airline
st.subheader("Average Arrival Delay by Airline")

airline_delay = (
    analytics_df.groupby("Reporting_Airline")["ArrDelayMinutes"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(airline_delay)

# Average delay by departure hour
st.subheader("Average Arrival Delay by Departure Hour")

hour_delay = (
    analytics_df.groupby("Scheduled_Dep_Hour")["ArrDelayMinutes"]
    .mean()
    .sort_index()
)

st.line_chart(hour_delay)

# Top 10 busiest origin airports by flight count
st.subheader("Top 10 Origin Airports by Flight Count")

airport_flights = (
    analytics_df["Origin"]
    .value_counts()
    .head(10)
)

st.bar_chart(airport_flights)



# ==========================================
# AIRPORT CONGESTION ANALYSIS
# ==========================================

st.divider()
st.header("🛫 Airport Traffic Analysis")

st.write(
    "Explore historical departure traffic across different airports."
)

airport_summary = (
    analytics_df.groupby("Origin")
    .agg(
        Total_Flights=("Origin", "count"),
        Average_Delay=("ArrDelayMinutes", "mean")
    )
    .reset_index()
)

airport_summary = airport_summary.sort_values(
    by="Total_Flights",
    ascending=False
)

st.subheader("Top 10 Airports by Departure Traffic")

top_airports = airport_summary.head(10)

st.bar_chart(
    top_airports.set_index("Origin")["Total_Flights"]
)

st.subheader("Airport Traffic Details")

st.dataframe(
    top_airports.rename(columns={
        "Origin": "Airport",
        "Total_Flights": "Total Flights",
        "Average_Delay": "Average Arrival Delay (Minutes)"
    }),
    use_container_width=True
)

st.caption(
    "Note: This is a historical flight-volume analysis, "
    "not a measurement of actual airport capacity or live congestion."
)



# ==========================================
# FLIGHT ROUTE ANALYSIS
# ==========================================

st.divider()
st.header("🛩️ Flight Route Analysis")

route_summary = (
    analytics_df.groupby(["Origin", "Dest"])
    .agg(
        Total_Flights=("ArrDelayMinutes", "count"),
        Average_Delay=("ArrDelayMinutes", "mean")
    )
    .reset_index()
)

route_summary["Route"] = (
    route_summary["Origin"] + " → " + route_summary["Dest"]
)

# Top 10 routes by flight volume
st.subheader("Top 10 Busiest Flight Routes")

top_routes = route_summary.nlargest(10, "Total_Flights")

st.bar_chart(
    top_routes.set_index("Route")["Total_Flights"]
)

# Top 10 routes by average delay
st.subheader("Top 10 Routes by Average Arrival Delay")

delayed_routes = route_summary.nlargest(10, "Average_Delay")

st.bar_chart(
    delayed_routes.set_index("Route")["Average_Delay"]
)

# Route details
st.subheader("Complete Route Details")

st.dataframe(
    route_summary.sort_values(
        by="Total_Flights",
        ascending=False
    ),
    use_container_width=True
)



# ==========================================
# MODEL FEATURE IMPORTANCE
# ==========================================

st.divider()
st.header("🔍 Machine Learning Feature Importance")

st.write(
    "Explore which input features contribute most "
    "to the Random Forest model's predictions."
)

importance_path = (
    PROJECT_DIR / "reports" / "feature_importance.csv"
)

if importance_path.exists():

    importance_data = pd.read_csv(importance_path)

    top_importance = importance_data.head(15)

    st.subheader("Top 15 Important Features")

    chart_data = top_importance.sort_values(
        by="Importance",
        ascending=True
    )

    st.bar_chart(
        chart_data.set_index("Feature")["Importance"],
        horizontal=True
    )

    st.dataframe(
        top_importance,
        use_container_width=True
    )

else:
    st.warning(
        "Feature importance report not found. "
        "Run src/feature_importance.py first."
    )
