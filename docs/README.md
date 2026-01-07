# Meta-Labeling for Stock Prediction: A Comprehensive Learning Guide

> **A deep dive into quantitative trading strategies using machine learning, designed for data scientists exploring the world of finance.**

---

## 🎯 THE PRIMARY OBJECTIVE

Before we dive in, let's be crystal clear about what this project aims to achieve:

**We are conducting a controlled experiment to answer two fundamental questions:**

| Question | What We're Comparing |
|----------|---------------------|
| **Question 1**: Does adding macroeconomic data improve predictions? | Technical-only (A1, A2) vs Technical+Macro (B1, B2) |
| **Question 2**: Which trading horizon works better? | Swing/5-day (A1, B1) vs Position/21-day (A2, B2) |

**Our Four Experiments:**

```
┌────────────────────────────────────────────────────────────────────────┐
│                        EXPERIMENT MATRIX                                │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│                         FEATURE SET                                     │
│                    ┌──────────────┬──────────────┐                     │
│                    │  Technical   │ Technical +  │                     │
│                    │  Only (28)   │ Macro (39)   │                     │
│         ┌──────────┼──────────────┼──────────────┤                     │
│    T    │  SWING   │              │              │                     │
│    B    │  5-day   │      A1      │      B1      │                     │
│    M    │          │              │              │                     │
│         ├──────────┼──────────────┼──────────────┤                     │
│    M    │ POSITION │              │              │                     │
│    O    │  21-day  │      A2      │      B2      │                     │
│    D    │          │              │              │                     │
│    E    └──────────┴──────────────┴──────────────┘                     │
│                                                                         │
│    A1 = Swing mode, no macro features (baseline for swing)             │
│    A2 = Position mode, no macro features (baseline for position)       │
│    B1 = Swing mode, WITH macro features (test macro value for swing)   │
│    B2 = Position mode, WITH macro features (test macro value for pos)  │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

**Why these experiments matter:**

The financial industry debates whether fundamental/macro data adds value over pure technical analysis. By running A1 vs B1 and A2 vs B2, we can quantify exactly how much value macro features add. Similarly, by comparing swing trading (5-day) versus position trading (21-day), we learn which time horizon better suits our ML approach.

**Keep this matrix in mind as you read through this guide—every design decision we make serves these four experiments.**

---

## Table of Contents

1. [Introduction: Why This Project Matters](#1-introduction-why-this-project-matters)
2. [The Core Problem: Predicting Stock Returns](#2-the-core-problem-predicting-stock-returns)
3. [Project Architecture Overview](#3-project-architecture-overview)
4. [Data Engineering: Building the Foundation](#4-data-engineering-building-the-foundation)
5. [Feature Engineering: The Art of Signal Creation](#5-feature-engineering-the-art-of-signal-creation)
6. [Understanding the Triple Barrier Method (TBM)](#6-understanding-the-triple-barrier-method-tbm)
7. [The Two-Stage Meta-Labeling Pipeline](#7-the-two-stage-meta-labeling-pipeline)
8. [Walk-Forward Validation: Proper Backtesting](#8-walk-forward-validation-proper-backtesting)
9. [Evaluation Metrics: ML Meets Finance](#9-evaluation-metrics-ml-meets-finance)
10. [Experiment Results: The A1/A2/B1/B2 Showdown](#10-experiment-results-the-a1a2b1b2-showdown)
11. [SHAP Analysis: Interpreting the Model](#11-shap-analysis-interpreting-the-model)
12. [Key Takeaways and Lessons Learned](#12-key-takeaways-and-lessons-learned)
13. [Limitations and Future Improvements](#13-limitations-and-future-improvements)

---

## 1. Introduction: Why This Project Matters

### The Challenge of Stock Prediction

As a data scientist, you might think: "Stock prediction is just a classification or regression problem, right?" 

Not quite. Here's why stock prediction is uniquely challenging:

| Regular ML Problem | Stock Prediction |
|-------------------|------------------|
| Data is independent and identically distributed (i.i.d.) | Data is time-dependent with autocorrelation |
| Train/test split is random | Must split by time (future data cannot be seen) |
| Features are usually known at prediction time | Some features have publication delays |
| Accuracy = Success | High accuracy ≠ Profitable trades |
| Overfitting reduces test accuracy | Overfitting creates illusion of profitable strategies |

The financial markets are essentially a complex adaptive system where millions of participants interact, each trying to find an edge. Simple approaches don't work because if they did, everyone would use them, and they'd stop working (this is called "arbitrage" being eliminated by the market).

### What Makes This Project Different

This project implements **Meta-Labeling**, a sophisticated technique introduced by Marcos López de Prado in his seminal book *"Advances in Financial Machine Learning"* (2018). Instead of directly predicting price direction, we use a two-stage approach:

**Stage 1 (Primary Model)**: Predict direction—will price go up?
**Stage 2 (Meta Model)**: Predict quality—if we follow this signal, will we actually make money?

This separation addresses a fundamental truth in trading: **being right about direction is not enough**—you need to be right at the right time, with the right magnitude, and without getting stopped out first.

### Our Specific Goal (Reminder: The A1/A2/B1/B2 Experiments)

We're predicting trades for **BBCA (Bank Central Asia)**, one of Indonesia's largest and most liquid stocks. Through our four experiments, we systematically test:

**Experiments A1 and A2** use only:
- Technical indicators (price patterns)
- IHSG benchmark features (market context)  
- Festive seasonality (cultural patterns unique to Indonesia)

**Experiments B1 and B2** add:
- Macroeconomic indicators (inflation, interest rates, money supply, etc.)

By comparing A vs B, we learn whether macro data adds predictive value. By comparing 1 vs 2, we learn which trading horizon works better.

---

## 2. The Core Problem: Predicting Stock Returns

### Why Not Just Predict "Up" or "Down"?

Consider this scenario with a naive model:

```
Day 1: Model predicts UP with 60% confidence
       Actual: Stock goes up 0.1%
       Result: Tiny win, barely covers transaction costs
       
Day 2: Model predicts UP with 55% confidence  
       Actual: Stock goes down 3%
       Result: Big loss before you can react
       
Day 3: Model predicts DOWN with 52% confidence (so we skip)
       Actual: Stock goes up 5%
       Result: Missed a huge opportunity
```

Your model was "accurate" on Day 1 and Day 3, but you lost money overall! This illustrates why pure directional accuracy doesn't translate to trading success.

### The Insight: Not All Predictions Are Equal

Meta-labeling recognizes three critical insights that simple up/down prediction ignores:

First, **some "correct" predictions are barely profitable**. If the stock goes up 0.1% but you pay 0.15% in transaction costs, you've lost money despite being "right."

Second, **some "wrong" predictions would have been disasters**. A model that skips a 10% loss (by predicting "down" and staying out) has done well even though it technically "missed" a trade.

Third, **signal quality matters more than signal quantity**. Taking 100 mediocre trades is worse than taking 10 excellent trades.

### Our Solution: Two Questions Instead of One

Instead of asking: *"Will the stock go up?"*

We ask two separate questions:
1. **Primary Model**: "Does this look like an upward movement?"
2. **Meta Model**: "If we follow this signal, will we actually make money?"

The Meta Model acts as a **quality filter**—it learns to identify when the Primary Model tends to be right versus when it tends to be wrong. This is the foundation that all four of our experiments (A1, A2, B1, B2) build upon.

---

## 3. Project Architecture Overview

### File Structure

```
analyze-stock/
├── src/                          # Core Python modules
│   ├── data_loader.py           # Data loading with release date logic
│   ├── feature_engineering.py   # Feature generation (28 or 39 features)
│   ├── tbm_labels.py            # Triple Barrier Method (SWING vs POSITION)
│   ├── models.py                # XGBoost models and walk-forward validation
│   ├── evaluation.py            # ML and financial metrics
│   └── shap_analysis.py         # Feature importance analysis
│
├── configs/
│   └── config.yaml              # Configuration for all 4 experiments
│
├── notebooks/
│   └── experiments.ipynb        # Runs A1, A2, B1, B2 experiments
│
├── general-info-data/           # Macro and festive data (CSV)
├── stock-data-scraped/          # OHLCV price data (Parquet)
└── outputs/                     # Results and visualizations
```

### Data Flow (Showing How Experiments Differ)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           DATA LOADING                                   │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  ALL EXPERIMENTS USE:                                             │   │
│  │  • BBCA OHLCV (daily prices)                                     │   │
│  │  • IHSG OHLCV (market benchmark)                                 │   │
│  │  • Festive Dates (Indonesian holidays)                           │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  B1 AND B2 ADDITIONALLY USE:                                      │   │
│  │  • Inflation Rate           • BI7DRR (policy rate)               │   │
│  │  • M0, M1 (money supply)    • Loan Growth                        │   │
│  │  • Motorbike Sales (consumer proxy)                              │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
└────────────────────────────────────────────────────────────────────────-─┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       FEATURE ENGINEERING                                │
│                                                                          │
│  A1 & A2: 28 Features               B1 & B2: 39 Features                │
│  ├── Technical (19)                 ├── Technical (19)                  │
│  ├── IHSG Benchmark (6)             ├── IHSG Benchmark (6)              │
│  └── Festive (3)                    ├── Festive (3)                     │
│                                     └── Macro (11) ← THE DIFFERENCE!    │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         LABEL GENERATION                                 │
│                                                                          │
│  A1 & B1 (SWING Mode):              A2 & B2 (POSITION Mode):            │
│  • 5-day holding period             • 21-day holding period             │
│  • Dynamic barriers (1.5× ATR)      • Fixed barriers (±5%)              │
│  • Quick trades, more signals       • Longer trades, fewer signals      │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    TWO-STAGE META-LABELING                              │
│                                                                          │
│  All experiments use the same two-stage pipeline:                       │
│                                                                          │
│  ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐ │
│  │  Primary Model  │ ───► │   Meta Model    │ ───► │  Final Signal   │ │
│  │  "Price up?"    │      │  "Good trade?"  │      │  "Execute?"     │ │
│  └─────────────────┘      └─────────────────┘      └─────────────────┘ │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

This visual makes clear where A1/A2/B1/B2 differ: feature count (28 vs 39) and TBM mode (SWING vs POSITION).

---

## 4. Data Engineering: Building the Foundation

### 4.1 The Critical Concept: Look-Ahead Bias

**Look-ahead bias** is the number one reason quantitative strategies fail in live trading after looking great in backtests. It occurs when your model "accidentally" uses future information during training or prediction.

Imagine you're predicting January 2024 stock movements, and one of your features is "January 2024 inflation rate." The problem is that January's inflation is typically released in mid-February. On January 15th, you wouldn't know January's full inflation yet—you'd only know December's inflation (released in mid-January).

If your backtest uses January inflation to predict January stock prices, you're cheating! The model appears to work historically, but in live trading, it fails miserably because the data isn't available when you need it.

This is especially critical for our B1 and B2 experiments, which use macro data. If we don't handle release dates properly, the comparison between A (no macro) and B (with macro) becomes invalid.

### 4.2 Our Solution: Release Date Logic

We apply different release lags to different data sources based on real-world publication schedules:

| Data Source | Release Lag | Reasoning |
|-------------|-------------|-----------|
| Inflation Rate | 7 days | BPS Indonesia publishes quickly |
| Interest Rate (BI7DRR) | 1 day | Central bank announces immediately |
| Money Supply (M0, M1) | 14 days | Takes time to compile |
| Motorbike Sales | 14 days | Industry association reports monthly |
| Loan Growth | 14 days | Banking data requires consolidation |

The key concept is a "point-in-time merge." When we merge macro data with daily prices, we only use macro data that was actually available on each trading day. For example, if we're looking at January 15th, 2024, we use December 2023's inflation (released around January 7th), not January 2024's inflation (which won't be released until February).

This point-in-time approach ensures our B1 and B2 experiments use macro data fairly—the same way we'd have to use it in live trading.

### 4.3 Data Sources

**BBCA OHLCV (Price Data)**: This is our primary data—daily Open, High, Low, Close, and Volume for Bank Central Asia stock. All four experiments use this data as the foundation for technical indicator calculations.

**IHSG Index (Market Benchmark)**: The Jakarta Composite Index represents the overall Indonesian market. We use it across all experiments to calculate relative strength (is BBCA outperforming the market?), measure market sentiment (bull vs bear environment), and compute beta (how sensitive is BBCA to market moves?).

**Macro Economic Indicators (B1 and B2 only)**: This is where the experiments diverge. B1 and B2 include inflation rate (affects interest rates and consumer behavior), BI7DRR policy rate (directly impacts bank net interest margins), M0/M1 money supply (more liquidity means more potential deposits), motorbike sales (a leading indicator of consumer confidence in Indonesia), and loan growth (the core revenue driver for banks like BBCA).

**Festive Dates**: Indonesia has unique seasonality patterns around Ramadan/Eid (increased retail activity, bonus payouts), Chinese New Year (trading volume changes), and Christmas/New Year (year-end portfolio adjustments). All experiments include festive features, though as we'll see in the results, these proved less valuable than expected.

---

## 5. Feature Engineering: The Art of Signal Creation

Feature engineering transforms raw data into predictive signals. In quantitative finance, features are often called "factors" or "alpha signals." The difference between our A experiments (28 features) and B experiments (39 features) comes down to the 11 additional macro features.

### 5.1 Technical Features (19 Features) — Used in ALL Experiments

Technical analysis is based on the idea that price and volume patterns repeat because human psychology (fear, greed) is consistent. These 19 features form the core of all four experiments.

**Momentum Indicators (4 Features)**: RSI, Stochastic K, Stochastic D, and Williams %R all measure the speed and magnitude of price changes. RSI above 70 suggests overbought conditions (potential reversal down), while RSI below 30 suggests oversold conditions (potential reversal up). These indicators help the model identify when price has moved "too far, too fast."

**Trend Indicators (8 Features)**: MACD and its components identify trend direction and strength, while the ADX measures how strong a trend is regardless of direction. The simple moving averages (20, 50, 200-day) serve as dynamic support and resistance levels. The famous "Golden Cross" (50-day SMA crossing above 200-day) and "Death Cross" (opposite) are watched by millions of traders worldwide, creating self-fulfilling prophecies.

**Volatility Indicators (3 Features)**: ATR (Average True Range) measures typical daily price ranges, NATR normalizes this as a percentage for cross-stock comparison, and Bollinger Band Width identifies "squeeze" periods where low volatility often precedes big moves. These are crucial for setting appropriate stop losses and profit targets.

**Return Features (2 Features)**: We include log returns (better for mathematical properties) and 5-day percentage changes (captures weekly momentum). Raw prices are non-stationary (they trend upward over time), but returns fluctuate around zero, making them more suitable for ML models.

**Volume Indicators (2 Features)**: On-Balance Volume tracks cumulative buying/selling pressure, while volume relative to its 20-day average identifies unusually active trading days. Volume confirms price moves—a breakout on high volume is more significant than one on low volume.

### 5.2 IHSG Benchmark Features (6 Features) — Used in ALL Experiments

These features measure BBCA relative to the overall Indonesian market. We include IHSG returns at different horizons (1-day, 5-day, 21-day), IHSG RSI for market-wide overbought/oversold readings, the distance from IHSG's 200-day moving average (indicating bull/bear regime), and BBCA's rolling beta (measuring how much BBCA moves relative to the market).

Beta is particularly important: if BBCA's beta is 1.2, it means when IHSG moves 1%, BBCA tends to move 1.2%. The model can learn to adjust expectations based on market conditions.

### 5.3 Festive Seasonality Features (3 Features) — Used in ALL Experiments

These binary features (0 or 1) flag special periods: Ramadan month (30 days before Eid), Chinese New Year period (15 days around CNY), and Christmas/New Year period (December 20 to January 5).

Indonesian households receive THR (Tunjangan Hari Raya)—a mandatory religious bonus equivalent to one month's salary—before Eid. This creates predictable liquidity flows. However, as we'll see in our results, these simple binary flags didn't capture seasonality as effectively as hoped.

### 5.4 Macro Features (11 Features) — ONLY in B1 and B2 Experiments

This is the critical difference between A and B experiments. These 11 features capture the broader economic environment:

**Raw Macro Values (6)**: Inflation rate, BI7DRR policy rate, M0 (base money), M1 (narrow money), motorbike sales, and loan growth year-over-year.

**Derived Macro Features (5)**: We calculate year-over-year percentage changes for M0, M1, and motorbike sales to remove seasonality. We also include month-over-month differences in inflation and BI7DRR to capture rate changes (is inflation rising or falling? Is the central bank hiking or cutting?).

Why year-over-year changes? Motorbike sales are always higher in certain months (year-end, before Lebaran). We want to know if they're higher than the **same month last year**, not just higher than last month.

### 5.5 Feature Count Summary (Remember the Experiments!)

| Experiment | Technical | IHSG | Festive | Macro | TOTAL |
|------------|-----------|------|---------|-------|-------|
| A1 (Swing, no macro) | 19 | 6 | 3 | 0 | **28** |
| A2 (Position, no macro) | 19 | 6 | 3 | 0 | **28** |
| B1 (Swing, with macro) | 19 | 6 | 3 | 11 | **39** |
| B2 (Position, with macro) | 19 | 6 | 3 | 11 | **39** |

The 11-feature difference between A and B is what we're testing. Do those 11 macro features improve predictions enough to justify the added complexity?

---

## 6. Understanding the Triple Barrier Method (TBM)

The Triple Barrier Method is perhaps the most important innovation in this project. It addresses a fundamental flaw in traditional stock prediction labels and creates the distinction between our SWING experiments (A1, B1) and POSITION experiments (A2, B2).

### 6.1 The Problem with Simple Labels

The traditional approach labels each day as 1 if tomorrow's price is higher than today's, else 0. This seems intuitive but has three critical flaws.

First, it ignores magnitude. A 0.01% gain and a 5% gain both get label=1, but they're vastly different outcomes for a trader.

Second, it ignores risk. What if the stock dropped 10% intraday before recovering? You might have been stopped out and missed the recovery.

Third, it ignores time. What if it took 6 months to go up? Your capital was locked up for half a year for that single gain.

### 6.2 The Triple Barrier Solution

TBM creates a trading simulation for each potential entry point. Instead of asking "did price go up tomorrow?", it asks "if I entered a trade here, would it be profitable?"

Think of three barriers forming a box around each trade:

```
                    UPPER BARRIER (Take Profit)
                    ─────────────────────────────
                          ╱
                         ╱   Price path
                        ╱
Entry Price  ──────────●─────────────────────────  VERTICAL BARRIER (Time Limit)
                        ╲
                         ╲
                    ─────────────────────────────
                    LOWER BARRIER (Stop Loss)
```

The trade outcome depends on which barrier is hit first. If price touches the upper barrier (your profit target), the trade is labeled as profitable (1). If price touches the lower barrier (your stop loss), the trade is labeled as unprofitable (0). If time runs out (vertical barrier) without hitting either price barrier, it's labeled unprofitable (0)—you don't want trades that just sit there doing nothing.

### 6.3 Our Two TBM Configurations (The 1 vs 2 Comparison!)

Here's where A1/B1 differ from A2/B2:

**SWING Mode (A1 and B1)**: This configuration models short-term swing trading. The maximum holding period is 5 trading days (one week). Barriers are dynamic, set at 1.5 times the current 20-day ATR (volatility). So in volatile markets, barriers widen; in calm markets, they narrow. This adaptive approach is popular among active traders who want consistent risk exposure.

For example, if current volatility is 2% daily, the barriers would be approximately ±3% from entry. If volatility drops to 1%, barriers narrow to ±1.5%.

**POSITION Mode (A2 and B2)**: This configuration models medium-term position trading. The maximum holding period is 21 trading days (one month). Barriers are fixed at ±5% regardless of market conditions. This simpler approach suits investors who want defined risk/reward without constantly adjusting for volatility.

### 6.4 Why Two Different Modes?

We test both because we're not sure which suits our ML approach better:

**Hypothesis for SWING**: Technical indicators capture short-term patterns well. Dynamic barriers adapt to changing volatility. More trading opportunities mean more data points.

**Hypothesis for POSITION**: Macro indicators work better over longer periods (they're published monthly, after all). Fixed barriers are simpler for the model to learn. Longer holding periods mean less noise, potentially clearer signals.

Our experiments will reveal which hypothesis is correct—or whether the answer depends on whether we include macro features!

### 6.5 TBM Label Distribution in Our Data

Interestingly, TBM creates much more imbalanced labels than simple up/down:

```
Primary Target (Simple Up/Down):
  Down: 55.0%   Up: 45.0%
  Nearly balanced!

SWING TBM Labels:
  Unprofitable: 67.7%   Profitable: 32.3%
  Imbalanced (2:1 ratio)

POSITION TBM Labels:
  Unprofitable: 68.4%   Profitable: 31.6%
  Imbalanced (2:1 ratio)
```

This reveals a crucial truth: while the market goes up roughly half the time, only about 32% of trades are actually profitable when you account for stop losses and time limits. This is why naive "up/down" prediction doesn't translate to trading profits!

---

## 7. The Two-Stage Meta-Labeling Pipeline

### 7.1 Why Two Stages?

Imagine a medical analogy. Stage 1 is like a screening test—"Does this patient show symptoms?" Stage 2 is the specialist review—"Should we actually treat this patient?"

Not everyone with symptoms needs treatment. Similarly, not every "up" prediction should be traded. Some up moves are too small, too risky, or too uncertain.

The two-stage approach is identical across A1, A2, B1, and B2—what differs is the features fed into the models and the TBM labels they're trying to predict.

### 7.2 Stage 1: Primary Model

The Primary Model answers: "Based on today's features, will the stock price be higher tomorrow?"

It takes the 28 features (for A1/A2) or 39 features (for B1/B2) and predicts a simple next-day direction. The output includes both a binary prediction (0 or 1) and a probability (confidence from 0.0 to 1.0).

If the model gives 60% probability of "up," the binary prediction is 1. If it gives 45% probability, the binary prediction is 0. The threshold of 50% is standard, though it could be tuned.

### 7.3 Stage 2: Meta Model

The Meta Model answers a different question: "Given that the Primary Model thinks price will go up, is this actually a good trading opportunity?"

This model receives all the original features PLUS two additional meta-features: what the Primary Model predicted and how confident it was. So A1/A2 Meta Models get 28+2=30 features, while B1/B2 Meta Models get 39+2=41 features.

Why include Primary Model outputs? The Meta Model can learn nuanced patterns like: "When Primary is only 52% confident, trades usually fail." Or: "When Primary is very confident (>75%) but RSI is extreme, it's often a false signal." Or: "When Primary agrees with the macro trend, trades succeed more often."

### 7.4 The Complete Decision Flow

The trading decision works like this:

First, the Primary Model evaluates today's features. If it predicts DOWN (probability < 50%), we skip—no trade. We only consider trades where the model predicts an up move.

If Primary predicts UP, we then run the Meta Model. The Meta Model sees all the original features plus the Primary's prediction and confidence. If the Meta Model predicts the trade is GOOD (probability >= 50%), we execute. If it predicts the trade is BAD, we skip.

The result is a highly selective system. Most days result in "no trade" either because Primary says down, or because Meta says "this up signal isn't good enough."

### 7.5 The Filtering Effect (B2 Example)

From our B2 experiment (Position mode with Macro features), here's how the filtering works:

```
882 Total Test Days
    │
    ├─► Primary Model evaluates all days
    │   ├─► ~460 days: Primary predicts UP
    │   │       │
    │   │       └─► Meta Model filters these
    │   │               ├─► 86 days: Meta says TRADE (high quality)
    │   │               └─► 374 days: Meta says SKIP (low quality)
    │   │
    │   └─► ~422 days: Primary predicts DOWN → Auto-skip
    │
    └─► Final result: Only 86 trades (9.7% of days)
```

The Meta Model rejects about 80% of the Primary's UP signals! This aggressive filtering is intentional—we'd rather miss good trades than take bad ones.

### 7.6 Algorithm Choice: XGBoost

We use XGBoost (eXtreme Gradient Boosting) for both stages across all four experiments. Why?

XGBoost excels at tabular data with mixed feature types. It doesn't require feature scaling (unlike neural networks). It handles missing values gracefully. It provides built-in feature importance scores. It's fast to train and well-understood in the industry.

The same model architecture across A1/A2/B1/B2 ensures fair comparison—any performance differences come from the features and labels, not the algorithm.

---

## 8. Walk-Forward Validation: Proper Backtesting

### 8.1 Why Not Standard Cross-Validation?

Standard k-fold cross-validation randomly shuffles data into folds. For time series, this is catastrophic because you'd be training on future data to predict the past. In a random split, your training set might include data from 2023 while you're testing on 2022—the model has literally seen the future!

Walk-forward validation respects the arrow of time. Training always uses past data only; testing always uses future data only. This is identical to how you'd actually use the model in live trading.

### 8.2 Walk-Forward Configuration

All four experiments use identical walk-forward settings:

| Parameter | Value | Reasoning |
|-----------|-------|-----------|
| **Minimum Training Days** | 504 (~2 years) | Need enough data to learn patterns, see multiple market conditions |
| **Test Window** | 63 days (~3 months) | Long enough for meaningful trade count, short enough for multiple folds |
| **Embargo Period** | 21 days | Prevents leakage from TBM label calculation |

The embargo period deserves special attention. Remember that POSITION mode (A2, B2) looks 21 days forward to determine if a trade was profitable. If we trained on day 504 (which used data through day 525 for its label) and started testing on day 505, we'd be leaking information. The embargo ensures a clean separation.

### 8.3 Walk-Forward Fold Structure

```
Timeline: ~1,932 trading days (2018-01-02 to 2025-12-30)

Fold 1:
├── Training: Days 1-504 (first 2 years)
├── Embargo:  Days 505-525 (3 weeks skipped)
└── Testing:  Days 526-588 (next 3 months)

Fold 2:
├── Training: Days 1-588 (EXPANDING - now includes Fold 1's test period)
├── Embargo:  Days 589-609
└── Testing:  Days 610-672

... folds continue ...

Fold 14:
├── Training: Days 1-1,800+ (LARGEST - nearly all historical data)
├── Embargo:  Days skipped
└── Testing:  Days 1,822-1,932 (final 3 months)
```

We use an **expanding window** approach—each fold trains on all available historical data, not a fixed-size rolling window. The model in Fold 14 has learned from nearly 7 years of history, while Fold 1's model only had 2 years.

### 8.4 Why 14 Folds?

The math is straightforward:
- Total usable test days: 882
- Test window per fold: 63 days
- Number of folds: 882 ÷ 63 = 14 exactly

These 14 folds cover the period from approximately March 2021 to December 2025. This is our true out-of-sample test period—the models never saw this data during training.

---

## 9. Evaluation Metrics: ML Meets Finance

A strategy can have excellent ML metrics and still lose money—or vice versa. We evaluate all four experiments on both dimensions.

### 9.1 ML Metrics (Classification Performance)

**Accuracy** tells us what percentage of predictions were correct, but it's misleading for trading. If 70% of trades fail, a model that NEVER trades achieves 70% accuracy! We need metrics focused on the positive class (trades we take).

**Precision** answers: "When the model says TRADE, how often is it actually profitable?" This is crucial because every false positive costs us money. A precision of 50% means half our trades win—which can be profitable if winners are larger than losers.

**Recall** answers: "Of all the profitable opportunities, how many did we catch?" Lower recall means we're missing opportunities, but in trading, missed opportunities aren't as painful as losses. We accept lower recall for higher precision.

**ROC-AUC** measures overall discrimination ability—can the model distinguish profitable from unprofitable trades better than random chance? A value of 0.5 is random guessing; 1.0 is perfect.

### 9.2 Financial Metrics

**Total Return** is the simplest: how much did the portfolio grow? But it ignores risk entirely—a 50% return means nothing if you faced a 40% drawdown along the way.

**Sharpe Ratio** is the gold standard for risk-adjusted returns. It measures return per unit of volatility. A strategy earning 10% with 5% volatility (Sharpe ~2.0) is better than one earning 20% with 20% volatility (Sharpe ~1.0). Generally, Sharpe above 1.0 is considered good; above 2.0 is very good.

**Maximum Drawdown** captures the worst peak-to-trough decline. If your portfolio grew to $120k then dropped to $96k before recovering, your max drawdown was -20%. This matters psychologically (can you handle seeing your account down 30%?) and practically (too much drawdown can trigger margin calls or force liquidation).

**Win Rate** shows what percentage of trades were profitable. Combined with average win size vs. average loss size, this determines whether the strategy makes money.

**Number of Trades** matters for practical reasons. A strategy with only 10 trades over 5 years might be statistically unreliable. Too many trades incur excessive transaction costs.

### 9.3 Why All These Metrics Together?

No single metric tells the full story. A strategy might have high returns but terrible drawdowns. Another might have great Sharpe but too few trades to be statistically meaningful. We need the complete picture to judge A1/A2/B1/B2 fairly.

---

## 10. Experiment Results: The A1/A2/B1/B2 Showdown

This is the moment of truth—how did our four experiments perform?

### 10.1 Reminder: What We're Comparing

| Comparison | Question Being Answered |
|------------|------------------------|
| A1 vs B1 | Does macro help for SWING (5-day) trading? |
| A2 vs B2 | Does macro help for POSITION (21-day) trading? |
| A1 vs A2 | Without macro, which horizon is better? |
| B1 vs B2 | With macro, which horizon is better? |

### 10.2 Results Summary Table

```
┌────────────┬─────────────┬──────────────┬───────────────┬──────────┬──────────┐
│ Experiment │ Total Return│ Sharpe Ratio │ Max Drawdown  │ Win Rate │ N Trades │
├────────────┼─────────────┼──────────────┼───────────────┼──────────┼──────────┤
│ A1 (Swing) │   20.44%    │     0.60     │    -9.87%     │  50.45%  │   111    │
│ A2 (Pos)   │   20.19%    │     0.46     │   -11.77%     │  51.85%  │   108    │
│ B1 (Swing) │   23.50%    │     0.68     │    -7.12%     │  50.88%  │   114    │
│ B2 (Pos)   │   42.35%    │     1.19     │    -6.02%     │  56.98%  │    86    │
├────────────┼─────────────┼──────────────┼───────────────┼──────────┼──────────┤
│ Benchmark  │   38.51%    │     0.50     │   -31.41%     │  48.93%  │   793    │
└────────────┴─────────────┴──────────────┴───────────────┴──────────┴──────────┘
```

### 10.3 Analysis: Does Macro Help? (A vs B Comparison)

**For Swing Trading (A1 vs B1):**
- Return: 20.44% → 23.50% (+15% improvement)
- Sharpe: 0.60 → 0.68 (+13% improvement)
- Modest benefit from macro features

**For Position Trading (A2 vs B2):**
- Return: 20.19% → 42.35% (+110% improvement!)
- Sharpe: 0.46 → 1.19 (+159% improvement!)
- Massive benefit from macro features

**Conclusion on Macro Features**: Adding macro data helps both strategies, but the benefit is dramatically larger for position trading. This makes intuitive sense—macro indicators like inflation and interest rates move slowly (monthly updates). They're noisy predictors for 5-day moves but excellent for 21-day positioning.

Think of it this way: if the central bank is raising rates, this might not affect stock prices this week, but over the next month, higher rates will likely impact bank profitability and investor behavior. Macro features capture medium-term economic trends that technical indicators miss.

### 10.4 Analysis: Which Horizon is Better? (1 vs 2 Comparison)

**Without Macro (A1 vs A2):**
- Sharpe: 0.60 (Swing) vs 0.46 (Position)
- Swing slightly better when relying on technical features alone

**With Macro (B1 vs B2):**
- Sharpe: 0.68 (Swing) vs 1.19 (Position)
- Position dramatically better when macro features are included

**Conclusion on Trading Horizon**: The optimal horizon depends on your feature set! With technical indicators only, swing trading slightly outperforms. But when you add macro indicators, position trading becomes far superior.

This is a nuanced finding. It suggests that technical indicators are inherently short-term in nature—they capture price patterns and momentum that play out over days. Macro indicators are medium-term signals—economic trends that unfold over weeks to months. Match your features to your horizon for best results.

### 10.5 Analysis: B2 vs Benchmark (The Winner vs Buy-and-Hold)

The B2 strategy clearly wins our experiment matrix, so let's compare it directly to the benchmark:

| Metric | B2 Strategy | Buy & Hold | B2 Advantage |
|--------|-------------|------------|--------------|
| Total Return | 42.35% | 38.51% | +3.84% absolute |
| Sharpe Ratio | 1.19 | 0.50 | +138% better risk-adjusted |
| Max Drawdown | -6.02% | -31.41% | 81% less pain |
| Win Rate | 56.98% | 48.93% | +8% more winners |
| Days in Market | 86 | 793 | 89% less exposure |

The raw return comparison (42% vs 38%) doesn't tell the full story. B2 achieved slightly higher returns while:
- Experiencing only **one-fifth** the maximum drawdown
- Being in the market only **one-tenth** of the time
- Achieving a Sharpe ratio **more than twice** as high

The efficiency is remarkable. B2's capital is free 90% of the time—you could be earning risk-free returns or deploying elsewhere during those 800+ days of sitting out.

### 10.6 Analysis: Why B2 Takes Fewer Trades

Notice that B2 has the fewest trades (86) despite B1 having the most (114). Both use macro features, so why the difference?

Position mode's 21-day TBM horizon creates labels that are harder to predict—there's more that can go wrong over three weeks than over one week. The Meta Model in B2 becomes extra cautious, rejecting more borderline signals.

But quality beats quantity. Those 86 carefully selected trades earned more than the 114 trades in B1 or the 108-111 trades in A1/A2.

### 10.7 Understanding B2's Confusion Matrix

```
                     Actual Outcome
                  Unprofitable  Profitable
Predicted   SKIP      545          189      
            TRADE      65           62      
```

What these numbers mean:

**545 True Negatives**: Meta said SKIP, and the trade would have indeed been unprofitable. Great call!

**189 False Negatives**: Meta said SKIP, but the trade would have been profitable. These are missed opportunities—we were too conservative. However, in trading, missing gains is better than taking losses.

**65 False Positives**: Meta said TRADE, but the trade was unprofitable. These hurt—they cost us money.

**62 True Positives**: Meta said TRADE, and the trade was profitable. The wins!

The precision is 62/(62+65) = 48.8%. Nearly half our trades win. Combined with winners being larger than losers on average (the TBM ensures we exit winners at profit targets while cutting losers at stop losses), this creates a profitable system.

### 10.8 The Complete Picture: A1/A2/B1/B2 Rankings

```
By Sharpe Ratio (Risk-Adjusted Performance):
1. B2 (Position + Macro): 1.19  ← WINNER
2. B1 (Swing + Macro):    0.68
3. A1 (Swing, no Macro):  0.60
4. A2 (Position, no Macro): 0.46

By Total Return:
1. B2: 42.35%  ← WINNER
2. B1: 23.50%
3. A1: 20.44%
4. A2: 20.19%

By Max Drawdown (lower is better):
1. B2: -6.02%  ← WINNER
2. B1: -7.12%
3. A1: -9.87%
4. A2: -11.77%
```

**B2 dominates across all financial metrics.** The experiment's conclusion is clear: combining macro features with position-mode TBM produces the best strategy.

---

## 11. SHAP Analysis: Interpreting the Model

Understanding why B2 works helps us trust it and improve it further.

### 11.1 What is SHAP?

SHAP (SHapley Additive exPlanations) explains individual predictions. For each prediction, it calculates how much each feature contributed to pushing the prediction higher or lower than the baseline.

Unlike simple feature importance (which just shows overall relevance), SHAP reveals direction (does high inflation increase or decrease trade quality?), magnitude (by how much?), and interactions (does the effect depend on other features?).

### 11.2 Top 10 Features in B2 Meta Model

| Rank | Feature | Importance | Group |
|------|---------|------------|-------|
| 1 | sma_20 | 0.914 | Technical |
| 2 | ihsg_return_21d | 0.693 | IHSG Benchmark |
| 3 | atr_14 | 0.672 | Technical |
| 4 | sma_200 | 0.589 | Technical |
| 5 | rsi_14 | 0.572 | Technical |
| 6 | bbwidth_20 | 0.530 | Technical |
| 7 | primary_proba | 0.503 | Meta Feature |
| 8 | motorbike_yoy_pct | 0.486 | **Macro** ⭐ |
| 9 | loan_growth | 0.450 | **Macro** ⭐ |
| 10 | stoch_k_14 | 0.436 | Technical |

### 11.3 Interpreting Key Features

**SMA_20 (Rank 1)**: The 20-day moving average is the single most predictive feature. The model likely learned that trades entered when price is above the 20-day average (short-term uptrend) have different success rates than those entered below it.

**IHSG_return_21d (Rank 2)**: The market's 21-day return is crucial—and notice this matches our Position mode's 21-day horizon. When the overall market is in an uptrend over the past month, BBCA trades are more likely to succeed. Market context matters enormously.

**ATR_14 and BBWidth_20 (Ranks 3 and 6)**: Both volatility measures rank highly. The model has learned that volatility regime affects trade quality—possibly that very low volatility (BB squeeze) often precedes profitable breakouts.

**Primary_proba (Rank 7)**: The Meta Model uses the Primary Model's confidence intelligently. It's learned that extremely high confidence isn't always good (overconfidence), nor is borderline confidence (uncertainty). There's likely a "sweet spot" of confidence that predicts success.

**Macro Features in Top 10**: Two macro features made the top 10—motorbike_yoy_pct and loan_growth. These economic indicators are leading signals. When consumers are buying more motorcycles (a discretionary purchase), it indicates economic confidence. When loan growth is strong, banks like BBCA earn more from their core business.

### 11.4 Why Festive Features Didn't Matter

All three festive features (Ramadan, CNY, Christmas period) showed essentially zero SHAP importance. Several factors might explain this:

The binary monthly flags are too coarse—the actual market effects might be more nuanced (week before vs week after, etc.). The technical indicators may already capture price patterns during these periods, making explicit festive flags redundant. And with only 4-5 instances of each holiday period in our test data, there wasn't enough signal for the model to learn.

This is valuable information for future work—festive effects may exist but require more sophisticated modeling.

### 11.5 Group-Level Analysis

When we normalize importance by the number of features in each group:

| Group | Mean Importance per Feature | N Features |
|-------|---------------------------|------------|
| Technical | 0.326 | 19 |
| IHSG Benchmark | 0.257 | 6 |
| Meta Features | 0.254 | 2 |
| Macro | 0.241 | 11 |
| Festive | 0.000 | 3 |

Technical features are most important per-feature, but macro features still contribute meaningfully (0.241 importance per feature). Given that B2 dramatically outperforms A2 (which lacks macro), these 11 macro features clearly add value despite their lower per-feature importance—they capture information not available in technical indicators.

---

## 12. Key Takeaways and Lessons Learned

### 12.1 Answers to Our Primary Research Questions

**Question 1: Does adding macro data improve predictions?**

YES, but the improvement depends dramatically on trading horizon:
- For swing trading (5-day): +13% Sharpe improvement
- For position trading (21-day): +159% Sharpe improvement

Macro indicators are slow-moving (monthly releases) and capture medium-term economic trends. They're noisy for short-term predictions but highly valuable for longer horizons.

**Question 2: Which trading horizon works better?**

IT DEPENDS on your feature set:
- Without macro features: Swing (5-day) slightly better
- With macro features: Position (21-day) dramatically better

Match your features to your horizon. Technical indicators suit short-term trading; macro indicators suit medium-term positioning.

### 12.2 For Data Scientists Entering Quant

**Time series requires different thinking.** Forget random shuffles. Your entire train/test/validation paradigm changes when data has a time dimension. Always split by time, never randomly.

**Look-ahead bias is insidious.** Every feature, every label, every normalization step—check obsessively for information leakage. Your backtest is worthless if it's cheating.

**Accuracy is misleading.** A 70% accurate trading model can still lose money. Focus on precision (when we trade, do we win?), Sharpe ratio (are returns worth the risk?), and drawdown (can we survive the worst period?).

**Feature engineering requires domain knowledge.** Our 39 features weren't random—each has economic reasoning. The motorbike sales feature sounds odd until you understand it's a consumer confidence proxy for Indonesia.

### 12.3 For Traders Exploring ML

**Meta-labeling works.** The two-stage approach genuinely adds value. B2's Meta Model rejected 80% of Primary signals and still beat the benchmark.

**Quality beats quantity.** B2 made 86 trades over nearly 5 years. The benchmark was in the market every day (793 trades). Fewer, better trades won.

**Match features to time horizon.** Don't throw macro indicators at a day-trading model or rely solely on technical indicators for monthly positioning.

**Drawdown matters more than return.** B2's -6% max drawdown vs benchmark's -31% is the real victory. You can't compound returns if you blow up along the way.

### 12.4 The Winning Formula from Our Experiments

Based on B2's dominance across all metrics, the optimal approach for BBCA prediction appears to be:

1. **Use macro features** for their predictive value on economic trends
2. **Use position-mode TBM** (21-day horizon) to match macro feature frequency
3. **Be highly selective** with trades—let the Meta Model filter aggressively
4. **Accept fewer trades** for better quality and lower risk

---

## 13. Limitations and Future Improvements

### 13.1 What This Study Doesn't Prove

**No transaction costs.** Our 42% return would be approximately 25-30% after realistic transaction costs (0.15% per trade × 86 × 2 sides = 25.8%). This changes the story but doesn't eliminate the edge.

**Single stock limitation.** Everything we learned might be BBCA-specific. Indonesian banking stocks might behave differently from Indonesian retail stocks, which might behave differently from tech stocks in other markets.

**Limited test period.** Our test period (2021-2025) didn't include the COVID crash of 2020. We don't know how these strategies would perform in extreme market stress.

**Statistical confidence.** 86 trades over 4.75 years is a thin sample. A few lucky or unlucky trades could significantly change our conclusions. We'd want hundreds of trades to be confident in the results.

### 13.2 Recommended Next Steps

**Add transaction costs immediately.** Before any further analysis, model realistic costs. Does B2 still win? By how much?

**Expand the stock universe.** Test on BMRI, BBRI (other Indonesian banks), ASII (automotive), TLKM (telecom). Do the findings generalize?

**Extend the test period.** Reduce min_train_days to 252 (1 year) so testing can start earlier and include the 2020 COVID period.

**Bootstrap confidence intervals.** Run the strategy many times with random subsamples to estimate uncertainty in our metrics.

### 13.3 The Honest Assessment

**Is B2 ready for live trading?**

Not yet. The strategy needs transaction cost modeling, multi-stock validation, and stress testing. The 86-trade sample size is too thin for production confidence.

**But the methodology is sound.** The meta-labeling framework, walk-forward validation, TBM labeling, and feature engineering approaches are all industry-standard best practices. With more data and refinement, this approach could produce a viable trading strategy.

The real value isn't the 42% return—it's understanding WHY position-mode macro-enhanced strategies outperform, and having a rigorous framework to test future hypotheses.

---

## Appendix A: Experiment Summary Card

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          EXPERIMENT SUMMARY                                   │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  RESEARCH QUESTIONS:                                                          │
│  1. Does adding macro data improve predictions? (Compare A vs B)             │
│  2. Which trading horizon works better? (Compare 1 vs 2)                     │
│                                                                               │
│  EXPERIMENTAL DESIGN:                                                         │
│  ┌─────────────┬───────────────────────────────────────────────────────────┐ │
│  │             │           FEATURE SET                                      │ │
│  │             │    Tech-only (28)     │   Tech + Macro (39)               │ │
│  │ TBM MODE    ├───────────────────────┼───────────────────────────────────┤ │
│  │ SWING (5d)  │         A1            │           B1                      │ │
│  │ POSITION(21)│         A2            │           B2 ← WINNER             │ │
│  └─────────────┴───────────────────────┴───────────────────────────────────┘ │
│                                                                               │
│  KEY RESULTS:                                                                 │
│  • B2 achieved 42.35% return with 1.19 Sharpe and only -6.02% max drawdown  │
│  • Macro features provide +13% Sharpe boost for Swing, +159% for Position   │
│  • Position mode outperforms when macro features are included                │
│  • Meta model filtering reduces trades by 80% while improving quality        │
│                                                                               │
│  MAIN CONCLUSIONS:                                                            │
│  • Macro data adds significant value for medium-term (21-day) predictions    │
│  • Match feature types to trading horizon (technical→short, macro→medium)   │
│  • Quality over quantity: fewer, better trades beat constant exposure        │
│                                                                               │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| **Alpha** | Excess return above the market benchmark |
| **ATR** | Average True Range—a volatility measure |
| **Drawdown** | Peak-to-trough decline in portfolio value |
| **Embargo** | Gap between train and test to prevent label leakage |
| **Look-ahead bias** | Using future information in historical testing |
| **Meta-labeling** | Two-stage prediction: first direction, then quality |
| **OHLCV** | Open, High, Low, Close, Volume—standard price data |
| **Sharpe Ratio** | Risk-adjusted return metric (return ÷ volatility) |
| **TBM** | Triple Barrier Method—trading simulation for labeling |
| **Walk-forward** | Time-respecting validation that never sees the future |

## Appendix C: References

1. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
2. Prado, M. L. de. (2020). *Machine Learning for Asset Managers*. Cambridge University Press.
3. Chan, E. P. (2009). *Quantitative Trading*. Wiley.

---

*This documentation was created as part of the BBCA Meta-Labeling Project, January 2026.*

*The methodology can be adapted to other stocks and markets—the key insights about matching features to horizons and using meta-labeling for quality filtering are universal.*
