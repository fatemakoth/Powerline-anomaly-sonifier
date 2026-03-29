import pandas as pd

DATA_PATH = "powerline_anomaly_sonifier/data/raw/household_power_consumption.txt"
OUTPUT_PATH = "powerline_anomaly_sonifier/data/processed/cleaned_data.parquet"


def load_data(path: str = DATA_PATH, nrows: int = None) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=';',
        na_values='?',
        low_memory=False,
        nrows=nrows,
    )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)
    df = df.drop(columns=['Date', 'Time'])
    df = df.set_index('Datetime')
    df = df.dropna()
    return df


def save_processed(df: pd.DataFrame, path: str = OUTPUT_PATH) -> None:
    df.to_parquet(path)


if __name__ == "__main__":
    raw = load_data()
    clean = clean_data(raw)
    save_processed(clean)
    print(f"Saved {len(clean)} rows to {OUTPUT_PATH}")
