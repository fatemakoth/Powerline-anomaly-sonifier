import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SCALER_PATH = "powerline_anomaly_sonifier/models/scaler.pkl"
MODEL_PATH = "powerline_anomaly_sonifier/models/isolation_forest.pkl"

FEATURE_COLS = [
    'Global_active_power', 'Global_reactive_power',
    'Voltage', 'Global_intensity',
    'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3',
]


def train(df: pd.DataFrame, contamination: float = 0.01) -> tuple:
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    model.fit(X_scaled)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(model, MODEL_PATH)
    return scaler, model


def load_model() -> tuple:
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    return scaler, model


def predict(df: pd.DataFrame, scaler=None, model=None) -> pd.DataFrame:
    if scaler is None or model is None:
        scaler, model = load_model()
    df = df.copy()
    X = df[FEATURE_COLS].values
    X_scaled = scaler.transform(X)
    df['anomaly_score'] = model.decision_function(X_scaled)
    df['is_anomaly'] = model.predict(X_scaled) == -1
    return df
