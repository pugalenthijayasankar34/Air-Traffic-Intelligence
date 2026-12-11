
# Predictive Air Traffic Delay Analysis

## 1. Project Overview

This project is a Machine Learning-based Flight Delay Prediction and Historical Air Traffic Analysis system.

It analyzes historical flight records and predicts estimated arrival delays based on airline, origin airport, destination airport, departure time, day, month, and flight distance.

The project also provides an interactive dashboard for exploring flight traffic patterns, airport activity, and route delays.

## 2. Project Objectives

- Predict estimated flight arrival delays.
- Analyze historical flight delay patterns.
- Identify airports with high departure traffic.
- Analyze busy flight routes.
- Compare Machine Learning models.
- Visualize important prediction features.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## 4. Dataset

Source: Bureau of Transportation Statistics (BTS), USA.

Dataset period: January 2023.

Original records: 538,837

Cleaned records: 341,362

Selected features:
- Reporting Airline
- Origin Airport
- Destination Airport
- Month
- Day of Week
- Scheduled Departure Hour
- Flight Distance

Target:
- Arrival Delay Minutes

## 5. Machine Learning Algorithms

1. Linear Regression
2. Random Forest Regression
3. Mean Baseline Model

## 6. Model Evaluation

| Model | MAE | RMSE | R2 Score |
|---|---:|---:|---:|
| Linear Regression | 30.80 | 65.50 | 0.0126 |
| Random Forest | 30.39 | 65.49 | 0.0129 |
| Mean Baseline | 31.39 | 65.92 | -0.0000 |

Random Forest achieved the best result among the tested models, although the improvement was small.

## 7. Dashboard Features

- Flight Delay Prediction
- Historical Flight Analytics
- Airline Delay Analysis
- Departure Hour Analysis
- Airport Traffic Analysis
- Flight Route Analysis
- Feature Importance Analysis
- Model Comparison

## 8. Project Structure

Air_Traffic_Prediction/
|
|-- data/
|   |-- flights.csv
|   |-- cleaned_flights.csv
|
|-- models/
|   |-- flight_delay_model.pkl
|   |-- random_forest_model.pkl
|
|-- src/
|   |-- inspect_dataset.py
|   |-- preprocess_data.py
|   |-- train_model.py
|   |-- predict.py
|   |-- train_random_forest.py
|   |-- compare_models.py
|   |-- feature_importance.py
|
|-- assets/
|   |-- feature_importance.png
|
|-- reports/
|   |-- model_comparison.csv
|   |-- feature_importance.csv
|
|-- main.py
|-- requirements.txt
|-- README.md

## 9. How to Run

Install dependencies:

pip install -r requirements.txt

Run the Streamlit dashboard:

python -m streamlit run main.py

## 10. Limitations

- The current dataset covers January 2023 only.
- Predictions are based on historical flight information.
- The model does not use live weather or real-time flight data.
- R2 score is low, so prediction performance needs improvement.
- Airport traffic analysis represents historical flight volume, not actual airport capacity or live congestion.

## 11. Future Enhancements

- Include multiple years of flight data.
- Integrate weather forecast information.
- Improve prediction performance.
- Add real-time flight data integration.
- Explore advanced trajectory prediction methods.
- Develop airport congestion optimization methods.

## 12. Conclusion

This project demonstrates how Machine Learning and data visualization can be used to analyze historical flight delays and estimate arrival delays.

It provides an interactive dashboard for exploring airline, airport, and flight route patterns.
