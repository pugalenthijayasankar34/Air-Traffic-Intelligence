
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Air Traffic Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
DATA_PATH = BASE_DIR / "data" / "cleaned_flights.csv"
IMPORTANCE_PATH = BASE_DIR / "reports" / "feature_importance.csv"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
CSS_PATH = BASE_DIR / "style.css"


# ==========================================
# LOAD EXTERNAL CSS
# ==========================================

def load_css():
    if CSS_PATH.exists():
        with open(CSS_PATH, "r", encoding="utf-8") as file:
            css = file.read()

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning("style.css file not found!")


load_css()


# ==========================================
# LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    analytics_df = load_data()

except Exception as error:
    st.error(f"Unable to load files: {error}")
    st.stop()


# ==========================================
# PREMIUM PLOTLY CHART THEME
# ==========================================

BLUE_COLORS = [
    "#B9C8FF",
    "#879CFF",
    "#7763E8",
    "#536DDE",
    "#3155D9",
    "#263A83"
]


def apply_chart_theme(fig, title, height=420):

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(
                size=21,
                color="#3730A3",
                family="Arial"
            ),
            x=0.02,
            xanchor="left"
        ),

        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",

        font=dict(
            family="Arial",
            size=12,
            color="#52617F"
        ),

        height=height,

        margin=dict(
            l=35,
            r=25,
            t=70,
            b=45
        ),

        hoverlabel=dict(
            bgcolor="#263A83",
            font_color="white",
            font_size=13
        ),

        showlegend=False
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color="#52617F")
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E5EAF8",
        zeroline=False,
        showline=False,
        tickfont=dict(color="#52617F")
    )

    return fig


# ==========================================
# COMMON BAR CHART FUNCTION
# ==========================================

def show_bar_chart(
    series,
    title,
    horizontal=False,
    x_title=None,
    y_title=None,
    height=420
):

    chart_df = series.rename("Value").reset_index()

    chart_df.columns = ["Category", "Value"]

    if horizontal:

        fig = px.bar(
            chart_df,
            x="Value",
            y="Category",
            orientation="h",
            color="Value",
            color_continuous_scale=BLUE_COLORS
        )

        fig.update_traces(
            marker_line_width=0,
            opacity=0.95,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Value: %{x:,.2f}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

    else:

        fig = px.bar(
            chart_df,
            x="Category",
            y="Value",
            color="Value",
            color_continuous_scale=BLUE_COLORS
        )

        fig.update_traces(
            marker_line_width=0,
            opacity=0.95,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Value: %{y:,.2f}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

    fig = apply_chart_theme(
        fig,
        title,
        height
    )

    if x_title:
        fig.update_xaxes(title_text=x_title)

    if y_title:
        fig.update_yaxes(title_text=y_title)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# ==========================================
# COMMON LINE CHART FUNCTION
# ==========================================

def show_line_chart(series, title):

    chart_df = series.rename("Value").reset_index()

    chart_df.columns = ["Category", "Value"]

    fig = px.line(
        chart_df,
        x="Category",
        y="Value",
        markers=True
    )

    fig.update_traces(
        line=dict(
            color="#536DDE",
            width=4
        ),
        marker=dict(
            color="#7763E8",
            size=8,
            line=dict(
                color="#FFFFFF",
                width=2
            )
        ),
        fill="tozeroy",
        fillcolor="rgba(83,109,222,0.10)",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Average Delay: %{y:.2f} minutes"
            "<extra></extra>"
        )
    )

    fig = apply_chart_theme(
        fig,
        title
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def show_header(title, subtitle):

    st.title(title)
    st.caption(subtitle)
    st.divider()


def show_metrics(data):

    total = len(data)

    if total == 0:
        average = 0
        delayed = 0
        on_time = 0

    else:

        average = data["ArrDelayMinutes"].mean()

        if pd.isna(average):
            average = 0

        delayed = int(
            (data["ArrDelayMinutes"] > 15).sum()
        )

        on_time = total - delayed

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("✈️ Total Flights", f"{total:,}")

    c2.metric(
        "⏰ Average Delay",
        f"{average:.2f} min"
    )

    c3.metric(
        "🔴 Delayed Flights",
        f"{delayed:,}"
    )

    c4.metric(
        "🟢 On-Time Flights",
        f"{on_time:,}"
    )


def show_insights(data):

    total = len(data)

    if total == 0:
        st.info(
            "No flights available for the selected filters."
        )
        return

    delayed = int(
        (data["ArrDelayMinutes"] > 15).sum()
    )

    percentage = delayed / total * 100

    st.subheader("🤖 Flight Data Insights")

    st.write(
        f"{percentage:.2f}% of the selected flights "
        "experienced an arrival delay greater than 15 minutes."
    )

    st.caption(
        "This insight is calculated from historical flight data."
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("✈️ AIR INTEL")

    st.caption("Flight Analytics Platform")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Page",
        [
            "🏠 Dashboard",
            "🔮 Flight Prediction",
            "📊 Historical Analytics",
            "🛫 Airport Traffic",
            "🌐 Route Analysis",
            "🧠 Feature Importance",
            "📈 Model Comparison"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DATA SOURCE")

    st.write("BTS USA")
    st.write("January 2023 Dataset")

    st.divider()



# ==========================================
# 1. DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    show_header(
        "✈️ Air Traffic Intelligence",
        "Predictive Flight Delay and Historical Traffic Analytics"
    )

    st.subheader("Flight Data Filters")

    c1, c2, c3 = st.columns(3)

    with c1:

        airline = st.selectbox(
            "Select Airline",
            ["All"] + sorted(
                analytics_df["Reporting_Airline"]
                .dropna().unique().tolist()
            )
        )

    with c2:

        origin = st.selectbox(
            "Select Origin Airport",
            ["All"] + sorted(
                analytics_df["Origin"]
                .dropna().unique().tolist()
            )
        )

    with c3:

        destination = st.selectbox(
            "Select Destination Airport",
            ["All"] + sorted(
                analytics_df["Dest"]
                .dropna().unique().tolist()
            )
        )

    filtered_df = analytics_df.copy()

    if airline != "All":
        filtered_df = filtered_df[
            filtered_df["Reporting_Airline"] == airline
        ]

    if origin != "All":
        filtered_df = filtered_df[
            filtered_df["Origin"] == origin
        ]

    if destination != "All":
        filtered_df = filtered_df[
            filtered_df["Dest"] == destination
        ]

    st.divider()

    st.subheader("Platform Overview")

    show_metrics(filtered_df)

    st.divider()

    if filtered_df.empty:

        st.warning(
            "No flights found for the selected filters."
        )

    else:

        st.subheader("Airline Delay Overview")

        airline_delay = (
            filtered_df.groupby("Reporting_Airline")[
                "ArrDelayMinutes"
            ]
            .mean()
            .sort_values(ascending=False)
        )

        show_bar_chart(
            airline_delay,
            "Average Arrival Delay by Airline",
            x_title="Airline",
            y_title="Average Delay (Minutes)"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Top Airports by Average Delay")

            airport_delay = (
                filtered_df.groupby("Origin")[
                    "ArrDelayMinutes"
                ]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )

            show_bar_chart(
                airport_delay,
                "Top 10 Airports by Average Delay",
                horizontal=True,
                x_title="Average Delay (Minutes)",
                y_title="Airport",
                height=400
            )

        with c2:

            st.subheader("Departure Hour Analysis")

            hour_delay = (
                filtered_df.groupby("Scheduled_Dep_Hour")[
                    "ArrDelayMinutes"
                ]
                .mean()
                .sort_index()
            )

            show_line_chart(
                hour_delay,
                "Average Delay by Departure Hour"
            )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Flight Delay Distribution")

            delayed = int(
                (filtered_df["ArrDelayMinutes"] > 15).sum()
            )

            on_time = len(filtered_df) - delayed

            distribution = pd.Series({
                "On-Time Flights": on_time,
                "Delayed Flights": delayed
            })

            show_bar_chart(
                distribution,
                "On-Time vs Delayed Flights",
                x_title="Flight Status",
                y_title="Number of Flights",
                height=350
            )

        with c2:

            show_insights(filtered_df)

        st.caption(
            f"Showing {len(filtered_df):,} flights "
            "based on selected filters."
        )

    st.info(
        "This dashboard analyzes historical January 2023 flight "
        "records. It does not display live flight information."
    )


# ==========================================
# 2. FLIGHT PREDICTION
# ==========================================

elif page == "🔮 Flight Prediction":

    show_header(
        "Flight Delay Prediction",
        "Estimate arrival delay using Machine Learning"
    )

    st.subheader("Enter Flight Information")

    c1, c2 = st.columns(2)

    with c1:

        airline = st.selectbox(
            "Select Airline",
            ["AA", "DL", "UA", "WN", "AS", "B6", "9E"]
        )

        origin = st.text_input(
            "Origin Airport Code",
            "JFK"
        ).upper().strip()

        month = st.selectbox(
            "Select Month",
            list(range(1, 13))
        )

        departure_hour = st.slider(
            "Scheduled Departure Hour",
            0, 23, 10
        )

    with c2:

        destination = st.text_input(
            "Destination Airport Code",
            "LAX"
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

    if st.button("✈️ Predict Flight Delay"):

        if not origin or not destination:

            st.error(
                "Please enter valid airport codes."
            )

        elif origin == destination:

            st.error(
                "Origin and destination must be different."
            )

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

            try:

                prediction = float(
                    model.predict(flight)[0]
                )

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

                    st.metric(
                        "Predicted Delay Level",
                        status
                    )

                st.success(
                    "Prediction completed successfully!"
                )

                st.info(
                    "Experimental prediction based on historical "
                    "January 2023 flight data. This is not a live prediction."
                )

            except Exception as error:

                st.error(
                    f"Prediction error: {error}"
                )


# ==========================================
# 3. HISTORICAL ANALYTICS
# ==========================================

elif page == "📊 Historical Analytics":

    show_header(
        "Historical Flight Analytics",
        "Explore airline and flight delay patterns"
    )

    show_metrics(analytics_df)

    st.divider()

    st.subheader("Average Arrival Delay by Airline")

    airline_delay = (
        analytics_df.groupby("Reporting_Airline")[
            "ArrDelayMinutes"
        ]
        .mean()
        .sort_values(ascending=False)
    )

    show_bar_chart(
        airline_delay,
        "Average Arrival Delay by Airline",
        x_title="Airline",
        y_title="Average Delay (Minutes)"
    )

    st.subheader("Average Arrival Delay by Departure Hour")

    hour_delay = (
        analytics_df.groupby("Scheduled_Dep_Hour")[
            "ArrDelayMinutes"
        ]
        .mean()
        .sort_index()
    )

    show_line_chart(
        hour_delay,
        "Average Delay by Departure Hour"
    )

    st.subheader("Top 10 Origin Airports by Flight Count")

    airport_flights = (
        analytics_df["Origin"]
        .value_counts()
        .head(10)
    )

    show_bar_chart(
        airport_flights,
        "Top 10 Origin Airports by Flight Count",
        horizontal=True,
        x_title="Number of Flights",
        y_title="Airport"
    )

    st.caption(
        "Historical January 2023 flight records."
    )


# ==========================================
# 4. AIRPORT TRAFFIC
# ==========================================

elif page == "🛫 Airport Traffic":

    show_header(
        "Airport Traffic Analysis",
        "Analyze historical departure traffic across airports"
    )

    airport_summary = (
        analytics_df.groupby("Origin")
        .agg(
            Total_Flights=("Origin", "count"),
            Average_Delay=("ArrDelayMinutes", "mean")
        )
        .reset_index()
        .sort_values(
            by="Total_Flights",
            ascending=False
        )
    )

    top_airports = airport_summary.head(10)

    st.subheader("Top 10 Airports by Departure Traffic")

    airport_traffic = (
        top_airports.set_index("Origin")["Total_Flights"]
    )

    show_bar_chart(
        airport_traffic,
        "Top 10 Airports by Departure Traffic",
        horizontal=True,
        x_title="Total Flights",
        y_title="Airport"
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

    st.info(
        "This represents historical flight volume, not actual "
        "airport capacity or live congestion."
    )


# ==========================================
# 5. ROUTE ANALYSIS
# ==========================================

elif page == "🌐 Route Analysis":

    show_header(
        "Flight Route Analysis",
        "Explore busiest routes and average arrival delays"
    )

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

    st.subheader("Top 10 Busiest Flight Routes")

    top_routes = route_summary.nlargest(
        10, "Total_Flights"
    )

    route_flights = (
        top_routes.set_index("Route")["Total_Flights"]
    )

    show_bar_chart(
        route_flights,
        "Top 10 Busiest Flight Routes",
        horizontal=True,
        x_title="Total Flights",
        y_title="Route"
    )

    st.subheader("Top 10 Routes by Average Arrival Delay")

    delayed_routes = route_summary.nlargest(
        10, "Average_Delay"
    )

    route_delays = (
        delayed_routes.set_index("Route")["Average_Delay"]
    )

    show_bar_chart(
        route_delays,
        "Top 10 Routes by Average Arrival Delay",
        horizontal=True,
        x_title="Average Delay (Minutes)",
        y_title="Route"
    )

    st.subheader("Complete Route Details")

    st.dataframe(
        route_summary.sort_values(
            by="Total_Flights",
            ascending=False
        ),
        use_container_width=True
    )


# ==========================================
# 6. FEATURE IMPORTANCE
# ==========================================

elif page == "🧠 Feature Importance":

    show_header(
        "Machine Learning Feature Importance",
        "Understand the features used by the Random Forest model"
    )

    if IMPORTANCE_PATH.exists():

        importance_data = pd.read_csv(
            IMPORTANCE_PATH
        )

        top_importance = importance_data.head(15)

        st.subheader("Top 15 Important Features")

        chart_data = top_importance.sort_values(
            by="Importance",
            ascending=True
        )

        feature_series = (
            chart_data.set_index("Feature")["Importance"]
        )

        show_bar_chart(
            feature_series,
            "Top 15 Feature Importance",
            horizontal=True,
            x_title="Importance Score",
            y_title="Feature",
            height=550
        )

        st.subheader("Feature Importance Details")

        st.dataframe(
            top_importance,
            use_container_width=True
        )

    else:

        st.warning(
            "Feature importance report not found. "
            "Run src/feature_importance.py first."
        )


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

elif page == "📈 Model Comparison":

    show_header(
        "Model Performance Comparison",
        "Compare the performance of tested regression models"
    )

    if COMPARISON_PATH.exists():

        comparison_df = pd.read_csv(
            COMPARISON_PATH
        )

        st.subheader("Model Evaluation Results")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        if "Model" in comparison_df.columns:

            if "MAE" in comparison_df.columns:

                st.subheader("MAE Comparison")

                mae_data = (
                    comparison_df.set_index("Model")["MAE"]
                )

                show_bar_chart(
                    mae_data,
                    "Mean Absolute Error Comparison",
                    x_title="Model",
                    y_title="MAE"
                )

            if "RMSE" in comparison_df.columns:

                st.subheader("RMSE Comparison")

                rmse_data = (
                    comparison_df.set_index("Model")["RMSE"]
                )

                show_bar_chart(
                    rmse_data,
                    "Root Mean Squared Error Comparison",
                    x_title="Model",
                    y_title="RMSE"
                )

        st.info(
            "Random Forest performed slightly better among the "
            "tested models, but its R² score is low. Further "
            "model improvement is required."
        )

    else:

        st.warning(
            "Model comparison report not found. "
            "Run src/compare_models.py first."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()


