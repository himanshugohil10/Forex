# FX Next-Day Return Forecasting

Quantitative research notebook benchmarking classical, machine-learning, and deep-learning models for **next-day FX log-return forecasting**. The study evaluates GBP/JPY, GBP/AUD, and AUD/JPY using a leakage-aware chronological research design and converts forecasts into a simple directional long/short strategy for out-of-sample evaluation.

> **Research project — not investment advice.** Results are a single historical backtest and do not include trading costs, slippage, liquidity constraints, financing, or live-execution effects.

## Research objective

Forecast the next trading day's close-to-close log return,

```math
r_{t+1} = \log\left(\frac{C_{t+1}}{C_t}\right),
```

from information available at time *t*. The aim is to compare whether different modelling families provide incremental forecasting or directional-trading value across three FX crosses.

| FX cross | Yahoo Finance ticker |
|---|---|
| GBP/JPY | `GBPJPY=X` |
| GBP/AUD | `GBPAUD=X` |
| AUD/JPY | `AUDJPY=X` |

## Highlights

- Benchmarks **ARIMA/SARIMAX, Prophet, XGBoost, LSTM, and a compact PatchTST** implementation.
- Downloads daily OHLC data with `yfinance`, beginning 2013-06-01 to preserve indicator warm-up history.
- Engineers causal technical, return, lag, and volatility features.
- Selects a pair-specific feature subset using training-set SHAP importance and validation-set top-*k* selection.
- Separates forecasting accuracy from economic performance with out-of-sample RMSE/MAE/R² and a directional-strategy Sharpe ratio, drawdown, win rate, and cumulative return.
- Uses GPU-capable PyTorch workflows for the neural models.

## Notebook workflow

```text
Daily OHLC data
      ↓
Next-day return target + causal feature engineering
      ↓
Chronological train / validation / test partitions
      ↓
Training-only SHAP ranking → validation selection of top-k features
      ↓
Model training and validation / early stopping
      ↓
Untouched test-set forecasts → accuracy metrics + directional backtest
```

### Feature set

The notebook constructs 25 raw engineered predictors before filtering non-stationary price-level fields from the feature-selection pool. Candidate signals include:

- 1-, 3-, and 5-day log returns; lagged returns and close prices
- Exponential moving averages (10/20/50), EMA spreads, and distance from EMA(20)
- RSI(14), MACD, and MACD histogram
- Candlestick body size
- 20-day Bollinger-band width and distance to upper/lower bands

Raw OHLC levels, lagged close levels, and EMA levels are excluded from SHAP selection to reduce price-level/regime memorisation.

### Temporal validation design

| Split | Period | Purpose |
|---|---|---|
| Train | Start of sample – 2022-12-31 | Model fitting, scaler fitting, and SHAP ranking |
| Validation | 2023-01-01 – 2023-12-31 | Select feature count and early stopping |
| Test | 2024-01-01 – latest downloaded observation | Final, out-of-sample reporting only |

The executed notebook snapshot contains 2,479–2,480 training rows, 259 validation rows, and 669–670 test rows per pair (depending on the final available quote).

## Models

| Model | Implementation | Research treatment |
|---|---|---|
| ARIMA | `statsmodels` SARIMAX with selected exogenous features | Small AIC grid on train data, then expanding-window one-step forecasts; refit every 15 trading days |
| Prophet | `prophet` with causal regressors | No built-in daily/weekly/yearly seasonality; regressors are values known at time *t* |
| XGBoost | `xgboost.XGBRegressor` | Standardised selected features; validation early stopping |
| LSTM | 2-layer PyTorch LSTM (64 hidden units) | 20-day feature windows, dropout, Adam/MSE, validation early stopping |
| PatchTST | Channel-independent PyTorch patch transformer | 20-day windows; 5-day patches, 2 encoder layers, 4 attention heads |

For sequential models, windows can use the tail of the prior chronological partition. This supplies legitimate prior context without exposing future observations.

## Leakage controls

The notebook is deliberately structured to avoid common time-series research errors:

- Features use backward-looking `shift`, `rolling`, and `ewm` operations; the sole forward shift creates the labelled target.
- Samples are never shuffled and date boundaries are strictly chronological.
- SHAP ranking is fit on the training partition only; the validation partition chooses the number of retained features (`10`, `15`, `20`, or `25`).
- `StandardScaler` is fit only on training data, then used in transform-only mode for validation and test data.
- ARIMA forecasting is walk-forward: each subsequent forecast sees only previously realised returns and known contemporaneous features.
- The test set is not used for feature selection, training, early stopping, or model choice.

## Out-of-sample results

The following is the notebook's executed test-set snapshot (data downloaded through 2026-08-03/04). Values will change when the notebook is rerun because the test window extends to the latest available Yahoo Finance observation.

### Best model by forecasting accuracy

| Pair | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| GBP/JPY | Prophet | 0.003895 | **0.005331** | 0.0045 |
| GBP/AUD | XGBoost | 0.003140 | **0.004336** | -0.0005 |
| AUD/JPY | Prophet | 0.004781 | **0.006760** | 0.0106 |

### Best directional strategy by Sharpe ratio

The strategy is long when the predicted return is positive and short when it is negative. Performance is calculated from daily log-return labels as implemented in the notebook.

| Pair | Model | Sharpe | Max drawdown | Win rate | Cumulative return |
|---|---|---:|---:|---:|---:|
| GBP/JPY | Prophet | **0.5863** | -7.88% | 54.03% | 13.06% |
| GBP/AUD | XGBoost | **0.0118** | -12.02% | 52.09% | -0.41% |
| AUD/JPY | PatchTST | **0.5166** | -8.53% | 49.93% | 14.19% |

### Interpretation

The results are appropriately modest for next-day FX returns: test R² values are close to zero, so these models explain very little realised return variation. Economic rankings also differ from RMSE rankings (for example, PatchTST has the strongest AUD/JPY Sharpe despite Prophet having the lowest RMSE). This is a useful reminder that point-forecast loss and trading utility are distinct objectives, and that any apparent edge needs robustness testing before use.

## Visual diagnostics

The notebook produces:

1. Pair-level SHAP feature-importance charts.
2. Actual-versus-predicted next-day log-return plots for every model/pair.
3. Test-period cumulative equity curves for all models.
4. Cross-pair RMSE and Sharpe comparison bar charts.

## Getting started

### 1. Clone and open the notebook

```bash
git clone <your-repository-url>
cd Forex
jupyter notebook forex-return-forecasting.ipynb
```

### 2. Install dependencies

The notebook installs a few packages when run on Kaggle. For a local environment, install the core stack first:

```bash
pip install numpy pandas matplotlib yfinance xgboost shap scikit-learn statsmodels torch prophet cmdstanpy holidays tqdm jupyter
```

### 3. Run the experiment

Run cells in order. The notebook automatically downloads fresh daily OHLC data, so an internet connection is required. A CUDA-enabled GPU is recommended for the LSTM and PatchTST sections, though the notebook selects CPU automatically if CUDA is unavailable.

On Kaggle, enable **Internet** and a **T4 x2** or **P100** accelerator. The first cell preserves Kaggle's pre-installed Torch build before installing the remaining packages.

## Evaluation methodology

### Statistical metrics

- **MAE** — average absolute return-forecast error.
- **RMSE** — penalises larger forecast errors more heavily; lower is better.
- **R²** — variance explained relative to a constant benchmark; often low for daily FX returns.

### Trading metrics

- **Sharpe ratio** — annualised using 252 trading days.
- **Maximum drawdown** — worst peak-to-trough loss in the strategy equity curve.
- **Win rate** — share of days with positive signed strategy return.
- **Cumulative return** — growth of a $1 notional under the frictionless directional rule.

## Limitations and next steps

- This is a daily close-to-close research backtest, not an executable trading system. Transaction costs, bid-ask spreads, slippage, market holidays, position sizing, leverage, and FX carry/financing are excluded.
- Hyperparameters are deliberately compact and are not the result of a nested walk-forward optimisation.
- Yahoo Finance FX data is convenient for research but should be replaced with an institutional-quality feed for production work.
- Repeated evaluation across market regimes, rolling re-training, confidence intervals, and benchmark comparison against naive/always-long rules would strengthen the evidence.
- A production extension should use volatility targeting, turnover controls, cost-aware portfolio construction, and a proper walk-forward or purged cross-validation protocol.

## Repository structure

```text
.
├── forex-return-forecasting.ipynb   # End-to-end research and backtest notebook
└── README.md                        # Project documentation
```

## Reproducibility

The notebook sets `SEED = 42` for Python, NumPy, and PyTorch. Exact results may still vary across data refreshes, library versions, hardware, and non-deterministic GPU operations. The data download endpoint is live; record a fixed data snapshot and environment lockfile before relying on any result for comparative research.

## Disclaimer

This repository is for educational and research purposes only. It does not constitute investment advice, a recommendation, or an offer to trade any financial instrument. Past backtest performance is not indicative of future results.
