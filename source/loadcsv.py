import pandas as pd
from pathlib import Path


def load_and_prep_data(filepath: Path, freq: str = 'MS') -> pd.Series:
    """Reads CSV, standardises columns, and resamples to monthly-start."""
    df = pd.read_csv(filepath)

    df.columns = df.columns.str.lower()
    if 'close' in df.columns:
        df = df.rename(columns={'close': 'price'})
    if 'dates' in df.columns:
        df = df.rename(columns={'dates': 'date'})

    if 'date' not in df.columns or 'price' not in df.columns:
        raise ValueError(f"Missing required date/price columns in {filepath}")

    df['date'] = pd.to_datetime(df['date'])
    df = df.dropna(subset=['date', 'price'])

    ts = df.set_index('date')['price'].sort_index()

    # Resample to monthly start and time interpolate gaps
    monthly_ts = ts.resample(freq).mean()
    monthly_ts = monthly_ts.interpolate(method='time')

    return monthly_ts