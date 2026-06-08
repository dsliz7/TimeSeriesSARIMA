# An Investigation into Univariate Predictability and Market Efficiency

## Introduction
The core objective of the project is to investigate whether monthly natural gas futures can be used for forecasting using a univariate SARIMA pipeline. The ticker used was NG=F which tracks the benchmark Henry Hub Natural Gas Futures, a stitched futures continuation contract, using Yahoo Finance. The scope of the modelling problem was narrow with its reliance on endogenous historical price data which acts as an information constraint. The pipeline consists of converting this price data into a cleaned monthly series to inspect its stationarity and dependence. A SARIMA model is then fitted, compared against baselines and records performance metrics to evaluate whether the model captures any predictive structure. It questions: given all historical observations up to a month t what can provide the best estimate for natural gas prices for the forecasted months h. The horizon is set to 3 months giving a short term operational horizon, this is preferred compared to a longer forecasted horizon such as 12 months, when considering the nature of a highly volatile commodity. Natural Gas has a multitude of exogenous drivers: weather, storage, Liquefied Natural Gas (LNG) exports, geopolitical events and seasonal demand, highlighting the amount of uncertainty in a commodities product and suitability in shorter term horizons. Inherent market complexities shifts the focus of the project to a more rigorous approach in statistical suitability and design consideration.

---

## Architectural Choices
The project is organised into a modular structure separating the data ingestion, loading, transformations, modelling, evaluation and a control script main.py. Forecasting projects can prove to be messy where data cleaning and modelling intertwined, by separating these concerns the pipelines becomes reproducible and auditable. Using a saved, static CSV instead of pulling live data every run minimises dataset drift.

---

## Monthly Resampling and Interpolation
Raw daily close data was aggregated into a monthly frequency, forcing a Month Start where missing gaps use time interpolation. Daily natural gas data is full of microstructure noise, such as, inventory shocks and contract rolls which become short lived. ARMA models also require an evenly spaced grid, by letting Lag 1 equate to 1 month ago, it satisfies this constraint, especially important for seasonal models.

---

## Data Transformation
Financial data is chaotic, the pipeline converts raw price data into a stationary object for suitability in linear time series modelling.

Price in time series data is heteroscedastic and needs stabilising in variance. Financial assets experience proportional shocks. The pipeline applies a logarithm transform to compress exponential price levels, forcing historical variability to become comparable across different market regimes. 

The integration hypothesis: to eliminate a stochastic trend known as a Unit Root, the pipeline applies a first difference, in log space, this isolates the data into velocity. A safeguard within main.py to use non differenced log-space data since the SARIMA(p,d,q) has d=1. Feeding differenced data into this would give us a second difference and models price acceleration, this destroys market signal.

---

## Diagnostics
The pipeline includes a multitude of statistical tests to support the judgement in model selection.

It uses both ADF, testing both at unit-root null, and KPSS, for stationary null. This establishes a robust diagnostic for the transformed, differenced log data as required for both.

Box-Jenkins reveals that all lags sit safely in the ACF/PACF (used for AR(p) and MA(q) terms), confidence bands. To force more complex parameters would let us map historical noise (overfitting), the pipeline identifies that for a univariate SARIMA model, ARIMA(0,1,0) is used.

---

## Results and Benchmark Validation
To evaluate the model, the pipeline uses Walk-Forward Validation using an expanding rolling origin of 48 months to prevent look ahead bias. The SARIMA model was evaluated against Naive baselines, (using last months price as todays), and uses Mean Absolute Percentage Error (MAPE).

| Model | Average MAPE (%) | Interpretation |
| :--- | :--- | :--- |
| **Naive Baseline** | 17.54% | Best benchmark; adapts instantly to the latest price regime. |
| **SARIMA (0,1,0)** | 19.64% | Underperforms naive; historical prices alone offer no exploitable edge. |
| **Seasonal Naive** | 43.44% | Poor performance; simple calendar repetition is statistically unreliable. |

Naive baselines outperform the SARIMA model. This proves that, at the selected horizon, historical prices are rapidly incorporated into the current price. Natural gas possess deep economic seasonality, (e.g., winter demand shocks, storage-filling summers), but the market will anticipate these meaning that the autocorrelation structure for seasonality is weak.

While a univariate model could not prove the Efficient Market Hypothesis (EMH), the results are consistent with market efficiency, suggesting that historical price information alone is insufficient to beat a last-price benchmark at this horizon.

---

## Limitations and Future Extensions
While the projects demonstrates a rigorous approach for the SARIMA models selection, it is univariate and fails to capture exogenous data like for example Crude Oil. It inherently assumes all the data is endogenous.

A few boundaries to push could be:
* **Ergodicity and Window Selection:** The expanding window assumes the full historical sample is ergodic. Given structural breaks in natural gas, future iterations could implement a rolling fixed window to drop obsolete market regimes, such as macro tailwinds or LNG export policy changes, this could prevent parameter contamination.
* **Transition to SARIMAX:** The natural gas market is driven by physical fundamentals, extending the pipeline to accept exogenous data, like storage levels and rig counts, could more accurately model the environment the commodity operates in, to try and capture alpha beyond the random walk the model performs.
* **Volatility Modelling (GARCH/ARCH):** SARIMA model the conditional mean, properly handle the volatility clustering in commodities markets, the pipeline could extend into a GARCH model to forecast conditional variance, sometimes labelled as risk.
* **Metrics Expansion:** MAPE is scale invariant, RMSE could penalise forecast misses more heavily.

## How to Run
```bash
1. Install Dependencies
Install the required packages using pip:

pip install -r requirements.txt

2. Execute the Pipeline
Run the data downloader script first, followed by the main forecasting pipeline control script:

# Step 1: Download historical price data
python utils/stocktocsv.py

# Step 2: Run transformations, stationarity checks, backtest, and forecast
python main.py
Dependency Specifications (requirements.txt)
Plaintext
numpy>=1.20.0
pandas>=1.3.0
matplotlib>=3.4.0
statsmodels>=0.13.0
yfinance>=0.2.0