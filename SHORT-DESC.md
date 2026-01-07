# Meta-Labeling ML Strategy: BBCA Stock Analysis

Comparing Technical-only vs Quantamental features for BBCA stock prediction using Meta-Labeling with Triple Barrier Method (2018-2025).

## Overview

This project implements a **two-stage meta-labeling pipeline** to predict profitable trading opportunities for BBCA (Bank Central Asia) stock on the Indonesian Stock Exchange (IHSG).

### Key Features
- **No Look-Ahead Bias**: Macro data merged using release date logic
- **Triple Barrier Method (TBM)**: Generates labels based on profit/stop-loss/time barriers
- **Walk-Forward Validation**: Expanding window with embargo period
- **SHAP Interpretability**: Group-normalized feature importance analysis
- **Regime Analysis**: COVID period (2020) vs normal market conditions

## Experiments

| Experiment | Features | TBM Mode | Description |
|------------|----------|----------|-------------|
| A1 | Technical + IHSG + Festive | Swing (5d) | Baseline, short-term |
| A2 | Technical + IHSG + Festive | Position (21d) | Baseline, long-term |
| B1 | Tech + IHSG + Festive + Macro | Swing (5d) | Quantamental, short-term |
| B2 | Tech + IHSG + Festive + Macro | Position (21d) | Quantamental, long-term |

## Project Structure

```
analyze-stock/
├── src/
│   ├── data_loader.py          # CSV/Parquet loading, release date logic
│   ├── feature_engineering.py  # Technical, IHSG, Festive, Macro features
│   ├── tbm_labels.py           # Triple Barrier Method labels
│   ├── models.py               # Primary + Meta XGBoost classifiers
│   ├── evaluation.py           # ML & financial metrics
│   └── shap_analysis.py        # Group-normalized SHAP analysis
├── notebooks/
│   └── experiments.ipynb       # Main experiment notebook
├── configs/
│   └── config.yaml             # Hyperparameters & settings
├── outputs/
│   ├── results/                # Experiment comparisons
│   └── shap/                   # SHAP plots & CSVs
├── stock-data-scraped/         # BBCA & IHSG OHLCV (parquet)
├── general-info-data/          # Macro indicator CSVs
└── test_pipeline.py            # End-to-end test script
```

## Quick Start

### Prerequisites
```bash
# Activate conda environment
conda activate mapi-quant

# Required packages
pip install pandas numpy xgboost scikit-learn shap matplotlib seaborn ta pyyaml pyarrow
```

### Run End-to-End Test
```bash
python test_pipeline.py
```

### Run Full Experiments (Notebook)
```bash
jupyter notebook notebooks/experiments.ipynb
```

## Feature Groups

### Technical (19 features)
- **Momentum**: RSI(14), Stochastic K/D(14), Williams %R(14)
- **Trend**: MACD(12,26,9), ADX(14), SMA(20,50,200), SMA Cross
- **Volatility**: ATR(14), Bollinger Band Width(20), NATR(14)
- **Returns**: Log return, 5-day % change
- **Volume**: OBV, Volume/SMA ratio

### IHSG Benchmark (6 features)
- Returns: 1d, 5d, 21d
- RSI(14), SMA 200 distance
- Rolling 60-day beta (BBCA vs IHSG)

### Festive Seasonality (3 features)
- `is_ramadan_month`: Dynamic, 30 days before Eid al-Fitr
- `is_cny_month`: Dynamic, 15 days around Chinese New Year
- `is_xmas_newyear_period`: Dec 15 - Jan 7

### Macro (11 features)
- **Levels**: Inflation rate, BI7DRR, M0, M1, Loan growth
- **YoY Growth**: M0, M1, Motorbike sales
- **Diffs**: Interest rate MoM, Inflation MoM
- **Derived**: Real rate (BI7DRR - inflation)

## Triple Barrier Method

| Mode | Vertical Barrier | Profit/Stop Width |
|------|------------------|-------------------|
| Swing | 5 trading days | 1.5 × rolling_std(20) |
| Position | 21 trading days | 5% fixed |

**Labels**:
- `1`: Profit barrier hit first (successful trade)
- `0`: Stop loss OR time barrier hit first

## Release Date Logic (No Look-Ahead Bias)

| Dataset | Release Lag |
|---------|-------------|
| Inflation | +7 days |
| Interest Rate | As-is (BI meeting date) |
| M0, M1, Motorbike, Loan | +14 days |

Macro data is forward-filled to daily frequency using `merge_asof` with `release_date <= trading_date`.

## Walk-Forward Validation

```
Train: [2018-01 to T]
Embargo: 21 trading days (excluded)
Test: [T+22d to T+85d] (≈3 months)
```

Expanding window, ~14 folds from 2021 to 2025.

## Evaluation Metrics

### ML Metrics (Meta Model, Class 1)
- Precision, Recall, F1-Score
- ROC-AUC

### Financial Metrics
- Cumulative Return
- Sharpe Ratio (annualized)
- Maximum Drawdown
- Win Rate
- Profit Factor

### Regime Analysis
- COVID period (2020-01 to 2020-12)
- Normal periods (2018-2019 + 2021-2025)

## Sample Results (Quick Test)

```
Meta Model:
  Accuracy: 0.705
  F1 (Class 1): 0.328
  ROC-AUC: 0.584

Strategy Performance:
  Total Return: 42.35% (vs 38.51% buy-hold)
  Sharpe Ratio: 1.19 (vs 0.50 buy-hold)
  Max Drawdown: -6.02%
  Win Rate: 56.98%
  N Trades: 86
```

## SHAP Analysis

Group-normalized feature importance allows fair comparison across feature groups:

```
Group            | Normalized Importance
-----------------|----------------------
Technical        | 0.326
IHSG Benchmark   | 0.257
Meta Features    | 0.254
Macro            | 0.241
Festive          | 0.000
```

**Key Question Answered**: Macro features (motorbike_yoy_pct, loan_growth) ranked in top 10 for the Position mode experiment.

## Notes

1. **Data Format**: OHLCV in Parquet, Macro in CSV with `d/m/yyyy` format
2. **Date Parsing**: Use `dayfirst=True` for macro CSVs
3. **Interest Rate**: BI7DRR dates are meeting dates (varies 14th-22nd of month)
4. **COVID Regime**: 2020 shows different patterns; metrics reported separately

## License

For research and educational purposes only. Not financial advice.
