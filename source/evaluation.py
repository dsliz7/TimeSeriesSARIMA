import logging
import numpy as np
import pandas as pd
from source.model import fit_and_forecast_sarima

logger = logging.getLogger(__name__)


def run_backtest(ts: pd.Series, horizon: int = 3, min_train_size: int = 48) -> pd.DataFrame:
    """Walk-forward validation, compares SARIMA against Naive baselines."""
    if len(ts) < min_train_size + horizon:
        raise ValueError(f"Dataset too small. Need > {min_train_size + horizon} rows.")

    results = []

    for i in range(min_train_size, len(ts) - horizon + 1):
        train = ts.iloc[:i]
        actuals = ts.iloc[i:i + horizon].values
        fold_date = train.index[-1]

        try:
            sarima_fcst = fit_and_forecast_sarima(train, horizon)['mean'].values
        except Exception as e:
            logger.warning(f"Skipping fold ending {fold_date.date()} due to fit error: {e}")
            continue

        # Baselines
        naive_fcst = np.repeat(train.iloc[-1], horizon)
        seasonal_naive_fcst = train.iloc[-12:-12 + horizon].values if len(train) >= 12 else naive_fcst

        # Metrics (MAPE)
        sarima_mape = np.mean(np.abs((actuals - sarima_fcst) / actuals)) * 100
        naive_mape = np.mean(np.abs((actuals - naive_fcst) / actuals)) * 100
        s_naive_mape = np.mean(np.abs((actuals - seasonal_naive_fcst) / actuals)) * 100

        results.append({
            'fold_date': fold_date,
            'sarima_mape': sarima_mape,
            'naive_mape': naive_mape,
            'seasonal_naive_mape': s_naive_mape
        })

    return pd.DataFrame(results)