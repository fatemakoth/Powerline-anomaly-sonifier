import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = [30, 60, 1440]) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f'rolling_mean_{w}'] = df['Global_active_power'].rolling(w).mean()
        df[f'rolling_std_{w}'] = df['Global_active_power'].rolling(w).std()
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    df = add_time_features(df)
    df = add_rolling_features(df)
    df = df.dropna()
    return df
