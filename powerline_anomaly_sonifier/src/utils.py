import pandas as pd
import numpy as np


def anomaly_to_sound_params(anomaly_score: float) -> dict:
    """Map an anomaly score to sonification parameters."""
    norm = np.clip(-anomaly_score, 0, 1)
    return {
        'frequency': 200 + norm * 800,
        'amplitude': 0.1 + norm * 0.9,
        'duration': 0.1 + norm * 0.4,
    }


def load_processed(path: str = "powerline_anomaly_sonifier/data/processed/cleaned_data.parquet") -> pd.DataFrame:
    return pd.read_parquet(path)
