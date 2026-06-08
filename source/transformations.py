import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

logger = logging.getLogger(__name__)


def transform_series(ts: pd.Series, method: str = 'log') -> pd.Series:
    """Applies transformation to stabilize variance."""
    if method == 'level':
        return ts
    elif method == 'log':
        valid_ts = ts[ts > 0]
        if len(valid_ts) < len(ts):
            logger.warning(f"Dropped {len(ts) - len(valid_ts)} non-positive values before log.")
        return np.log(valid_ts)
    elif method == 'returns':
        return np.log(ts[ts > 0]).diff().dropna()
    else:
        raise ValueError("Method must be 'level', 'log', or 'returns'")


def check_stationarity(ts: pd.Series) -> dict:
    """Runs ADF and KPSS tests. Target: ADF < 0.05, KPSS > 0.05."""
    clean_ts = ts.dropna()
    adf_res = adfuller(clean_ts)
    kpss_res = kpss(clean_ts, regression='c', nlags='auto')

    results = {
        'ADF_stat': round(adf_res[0], 4),
        'ADF_pvalue': round(adf_res[1], 4),
        'KPSS_stat': round(kpss_res[0], 4),
        'KPSS_pvalue': round(kpss_res[1], 4)
    }

    logger.info(f"Stationarity -> ADF p-val: {results['ADF_pvalue']}, KPSS p-val: {results['KPSS_pvalue']}")
    return results

#
def plot_diagnostics(ts: pd.Series, save_dir: str = None, lags: int = 36, seasonal_period: int = 12):
    """Generates STL and ACF/PACF plots. Saves to disk if save_dir is provided."""
    clean_ts = ts.dropna()

    # STL Decomposition
    stl = STL(clean_ts, period=seasonal_period, robust=True).fit()
    fig1 = stl.plot()
    fig1.set_size_inches(10, 6)
    plt.suptitle("STL Decomposition", fontsize=14)
    plt.tight_layout()

    if save_dir:
        fig1.savefig(f"{save_dir}/stl_decomposition.png")

    # ACF and PACF
    fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(clean_ts, lags=lags, ax=axes[0])
    plot_pacf(clean_ts, lags=lags, method='ywm', ax=axes[1])
    axes[0].set_title("Autocorrelation (ACF)")
    axes[1].set_title("Partial Autocorrelation (PACF)")
    plt.tight_layout()

    if save_dir:
        fig2.savefig(f"{save_dir}/acf_pacf.png")

    # Closes plots to save memory
    plt.close('all')