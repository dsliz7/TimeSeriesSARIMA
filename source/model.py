import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def fit_and_forecast_sarima(train_ts: pd.Series, horizon: int = 3,
                            order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """Fits SARIMA and returns forecasted mean and confidence intervals"""
    model = SARIMAX(train_ts,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False)

    res = model.fit(disp=False)
    fcst = res.get_forecast(steps=horizon)

    return {
        'mean': fcst.predicted_mean,
        'ci_lower': fcst.conf_int().iloc[:, 0],
        'ci_upper': fcst.conf_int().iloc[:, 1]
    }