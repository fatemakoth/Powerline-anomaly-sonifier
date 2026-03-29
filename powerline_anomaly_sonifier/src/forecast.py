import pandas as pd
import numpy as np


def resample_hourly(df: pd.DataFrame, col: str = 'Global_active_power') -> pd.Series:
    return df[col].resample('h').mean()


def moving_average_forecast(series: pd.Series, window: int = 24, steps: int = 24) -> pd.Series:
    last_values = series.iloc[-window:]
    forecast_values = np.full(steps, last_values.mean())
    last_ts = series.index[-1]
    forecast_index = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=steps, freq='h')
    return pd.Series(forecast_values, index=forecast_index, name='forecast')
