import os
import logging
import numpy as np
from pathlib import Path

# imports
from source.loadcsv import load_and_prep_data
from source.transformations import transform_series, check_stationarity, plot_diagnostics
from source.model import fit_and_forecast_sarima
from source.evaluation import run_backtest

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

if __name__ == '__main__':
    # config
    CSV_PATH = Path("data/NGF.csv")
    PLOT_DIR = "plots"
    HORIZON = 3
    TRANSFORM = 'log'

    SARIMA_ORDER = (0,1,0)
    SARIMA_SEASONAL = (0,0,0,12)

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find {CSV_PATH}. Please place data in the root directory.")

    os.makedirs(PLOT_DIR, exist_ok=True)
    logger.info("Starting SARIMA Pipeline...")

    # Data Prep
    ts = load_and_prep_data(CSV_PATH)
    ts_transformed = transform_series(ts, method=TRANSFORM)
    ts_differenced = ts_transformed.diff().dropna()

    # Diagnostics
    check_stationarity(ts_differenced)
    plot_diagnostics(ts_differenced, save_dir=PLOT_DIR)
    logger.info(f"Saved diagnostic plots to /{PLOT_DIR}")

    # Backtest
    logger.info("Running rolling backtest...")
    backtest_results = run_backtest(ts_transformed, horizon=HORIZON, min_train_size=48)

    print("\n--- Backtest Summary | Average MAPE % ---")
    print(backtest_results.drop(columns=['fold_date']).mean().round(2))

    # Forecast
    logger.info("\nGenerating final out-of-sample forecast...")
    final_model = fit_and_forecast_sarima(ts_transformed, horizon=HORIZON, # SARIMA has d=1
                                          order=SARIMA_ORDER,
                                          seasonal_order=SARIMA_SEASONAL)

    if TRANSFORM == 'log':
        final_fcst = np.exp(final_model['mean'])
    else:
        final_fcst = final_model['mean']

    print("\n--- Next 3 Months Forecast ---")
    print(final_fcst.round(3))