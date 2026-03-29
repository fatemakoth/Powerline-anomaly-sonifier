# Powerline Anomaly Sonifier

Detect anomalies in household power consumption data and sonify them using machine learning.

## Project Structure

```
powerline_anomaly_sonifier/
│
├── data/
│   ├── raw/
│   │   └── household_power_consumption.txt
│   └── processed/
│       └── cleaned_data.parquet
│
├── models/
│   ├── isolation_forest.pkl
│   └── scaler.pkl
│
└── src/
    ├── preprocess.py   # Load and clean raw data
    ├── features.py     # Time and rolling feature engineering
    ├── anomaly.py      # Isolation Forest anomaly detection
    ├── forecast.py     # Moving average forecasting
    └── utils.py        # Sonification helpers

app.py                  # Streamlit web app
main.ipynb              # Experimentation notebook
requirements.txt
README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```
