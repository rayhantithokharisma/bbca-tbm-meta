"""
Feature Engineering Module
==========================
Generates all features for the meta-labeling strategy:
- Technical indicators (from BBCA OHLCV)
- IHSG benchmark features
- Festive seasonality features (dynamic Ramadan/CNY/Xmas)
- Macro features (YoY growth, diffs, derived)

Uses the 'ta' library for technical indicators.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from pathlib import Path

# Import ta library for technical indicators
import ta
from ta.momentum import RSIIndicator, StochasticOscillator, WilliamsRIndicator
from ta.trend import MACD, ADXIndicator, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands


# =============================================================================
# TECHNICAL FEATURES (BBCA)
# =============================================================================

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to BBCA OHLCV data.
    
    Features added:
    - Momentum: RSI(14), Stochastic K/D(14), Williams %R(14)
    - Trend: MACD(12,26,9), ADX(14), SMA(20,50,200), SMA cross
    - Volatility: ATR(14), Bollinger Band Width(20), NATR(14)
    - Returns: log_return, pct_change_5d
    - Volume: OBV, volume_sma_ratio_20
    """
    df = df.copy()
    
    # Ensure we have required columns
    required = ['open', 'high', 'low', 'close', 'volume']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # -----------------------------
    # MOMENTUM INDICATORS
    # -----------------------------
    
    # RSI (14)
    rsi = RSIIndicator(close=df['close'], window=14)
    df['rsi_14'] = rsi.rsi()
    
    # Stochastic Oscillator (14, 3)
    stoch = StochasticOscillator(
        high=df['high'], low=df['low'], close=df['close'],
        window=14, smooth_window=3
    )
    df['stoch_k_14'] = stoch.stoch()
    df['stoch_d_14'] = stoch.stoch_signal()
    
    # Williams %R (14)
    willr = WilliamsRIndicator(high=df['high'], low=df['low'], close=df['close'], lbp=14)
    df['willr_14'] = willr.williams_r()
    
    # -----------------------------
    # TREND INDICATORS
    # -----------------------------
    
    # MACD (12, 26, 9)
    macd = MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    # ADX (14)
    adx = ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=14)
    df['adx_14'] = adx.adx()
    
    # Simple Moving Averages
    df['sma_20'] = SMAIndicator(close=df['close'], window=20).sma_indicator()
    df['sma_50'] = SMAIndicator(close=df['close'], window=50).sma_indicator()
    df['sma_200'] = SMAIndicator(close=df['close'], window=200).sma_indicator()
    
    # SMA Cross Signal: 1 if SMA50 > SMA200, else 0
    df['sma_cross_50_200'] = (df['sma_50'] > df['sma_200']).astype(int)
    
    # -----------------------------
    # VOLATILITY INDICATORS
    # -----------------------------
    
    # ATR (14)
    atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14)
    df['atr_14'] = atr.average_true_range()
    
    # Normalized ATR (as percentage of close)
    df['natr_14'] = (df['atr_14'] / df['close']) * 100
    
    # Bollinger Band Width (20, 2)
    bb = BollingerBands(close=df['close'], window=20, window_dev=2)
    df['bbwidth_20'] = bb.bollinger_wband()
    
    # -----------------------------
    # RETURN FEATURES (Stationarity)
    # -----------------------------
    
    # Log return (single period)
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 5-day percentage change
    df['pct_change_5d'] = df['close'].pct_change(periods=5)
    
    # -----------------------------
    # VOLUME INDICATORS
    # -----------------------------
    
    # On-Balance Volume (OBV)
    df['obv'] = ta.volume.on_balance_volume(close=df['close'], volume=df['volume'])
    
    # Volume SMA ratio (current volume / 20-day average)
    volume_sma_20 = df['volume'].rolling(window=20).mean()
    df['volume_sma_ratio_20'] = df['volume'] / volume_sma_20
    
    return df


# =============================================================================
# IHSG BENCHMARK FEATURES
# =============================================================================

def add_ihsg_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add IHSG benchmark features.
    
    Features added:
    - ihsg_return_1d, ihsg_return_5d, ihsg_return_21d
    - ihsg_rsi_14
    - ihsg_sma_200_distance (% distance from 200-day SMA)
    - bbca_beta_rolling_60 (rolling beta vs IHSG)
    """
    df = df.copy()
    
    # Ensure we have IHSG columns
    if 'ihsg_close' not in df.columns:
        raise ValueError("Missing ihsg_close column")
    
    # -----------------------------
    # IHSG RETURNS
    # -----------------------------
    
    df['ihsg_return_1d'] = df['ihsg_close'].pct_change(periods=1)
    df['ihsg_return_5d'] = df['ihsg_close'].pct_change(periods=5)
    df['ihsg_return_21d'] = df['ihsg_close'].pct_change(periods=21)
    
    # -----------------------------
    # IHSG RSI
    # -----------------------------
    
    ihsg_rsi = RSIIndicator(close=df['ihsg_close'], window=14)
    df['ihsg_rsi_14'] = ihsg_rsi.rsi()
    
    # -----------------------------
    # IHSG SMA 200 DISTANCE (Regime Indicator)
    # -----------------------------
    
    ihsg_sma_200 = SMAIndicator(close=df['ihsg_close'], window=200).sma_indicator()
    df['ihsg_sma_200_distance'] = (df['ihsg_close'] - ihsg_sma_200) / ihsg_sma_200 * 100
    
    # -----------------------------
    # BBCA BETA vs IHSG (Rolling 60-day)
    # -----------------------------
    
    # Calculate log returns for beta calculation
    bbca_returns = np.log(df['close'] / df['close'].shift(1))
    ihsg_returns = np.log(df['ihsg_close'] / df['ihsg_close'].shift(1))
    
    # Rolling covariance and variance (60 trading days ~ 3 months)
    rolling_window = 60
    rolling_cov = bbca_returns.rolling(window=rolling_window).cov(ihsg_returns)
    rolling_var = ihsg_returns.rolling(window=rolling_window).var()
    
    df['bbca_beta_rolling_60'] = rolling_cov / rolling_var
    
    return df


# =============================================================================
# FESTIVE SEASONALITY FEATURES
# =============================================================================

def load_festive_dates(data_dir: str = "general-info-data") -> pd.DataFrame:
    """Load and parse festive dates."""
    filepath = Path(data_dir) / "festive-dates.csv"
    df = pd.read_csv(filepath)
    
    # Clean Eid dates (remove * suffix)
    df['Eid al-Fitr (Earliest)'] = df['Eid al-Fitr (Earliest)'].str.replace('*', '', regex=False)
    
    # Parse dates
    df['cny_date'] = pd.to_datetime(df['Chinese New Year'])
    df['eid_date'] = pd.to_datetime(df['Eid al-Fitr (Earliest)'])
    df['xmas_date'] = pd.to_datetime(df['Christmas'])
    
    return df[['Year', 'cny_date', 'eid_date', 'xmas_date']]


def add_festive_features(df: pd.DataFrame, 
                         festive_df: pd.DataFrame,
                         ramadan_days_before: int = 30,
                         cny_days_around: int = 15) -> pd.DataFrame:
    """
    Add festive seasonality features (dynamic per year).
    
    Features added:
    - is_ramadan_month: 1 if within 30 days before Eid al-Fitr
    - is_cny_month: 1 if within 15 days before/after CNY date
    - is_xmas_newyear_period: 1 if Dec 15 <= date <= Jan 7
    
    Args:
        df: DataFrame with 'date' column
        festive_df: DataFrame with Year, cny_date, eid_date columns
        ramadan_days_before: Days before Eid to flag as Ramadan period
        cny_days_around: Days before/after CNY to flag
    """
    df = df.copy()
    
    # Initialize columns
    df['is_ramadan_month'] = 0
    df['is_cny_month'] = 0
    df['is_xmas_newyear_period'] = 0
    
    for idx, row in df.iterrows():
        date = row['date']
        year = date.year
        
        # Get festive dates for this year (and next year for Dec->Jan)
        year_data = festive_df[festive_df['Year'] == year]
        
        # -----------------------------
        # RAMADAN (Dynamic per year)
        # -----------------------------
        if len(year_data) > 0:
            eid_date = year_data['eid_date'].iloc[0]
            ramadan_start = eid_date - pd.Timedelta(days=ramadan_days_before)
            if ramadan_start <= date <= eid_date:
                df.at[idx, 'is_ramadan_month'] = 1
        
        # -----------------------------
        # CHINESE NEW YEAR (Dynamic per year)
        # -----------------------------
        if len(year_data) > 0:
            cny_date = year_data['cny_date'].iloc[0]
            cny_start = cny_date - pd.Timedelta(days=cny_days_around)
            cny_end = cny_date + pd.Timedelta(days=cny_days_around)
            if cny_start <= date <= cny_end:
                df.at[idx, 'is_cny_month'] = 1
        
        # Also check previous year's CNY for early January dates
        if date.month == 1:
            prev_year_data = festive_df[festive_df['Year'] == year]
            if len(prev_year_data) > 0:
                cny_date = prev_year_data['cny_date'].iloc[0]
                if cny_date.month == 1:  # CNY in same year January
                    cny_start = cny_date - pd.Timedelta(days=cny_days_around)
                    cny_end = cny_date + pd.Timedelta(days=cny_days_around)
                    if cny_start <= date <= cny_end:
                        df.at[idx, 'is_cny_month'] = 1
        
        # -----------------------------
        # CHRISTMAS/NEW YEAR PERIOD
        # Dec 15 to Jan 7 (fixed, cross-year)
        # -----------------------------
        if (date.month == 12 and date.day >= 15) or (date.month == 1 and date.day <= 7):
            df.at[idx, 'is_xmas_newyear_period'] = 1
    
    return df


def add_festive_features_vectorized(df: pd.DataFrame, 
                                    festive_df: pd.DataFrame,
                                    ramadan_days_before: int = 30,
                                    cny_days_around: int = 15) -> pd.DataFrame:
    """
    Vectorized version of festive features (faster).
    """
    df = df.copy()
    
    # Initialize columns
    df['is_ramadan_month'] = 0
    df['is_cny_month'] = 0
    df['is_xmas_newyear_period'] = 0
    
    # Christmas/New Year - simple vectorized condition
    df['is_xmas_newyear_period'] = (
        ((df['date'].dt.month == 12) & (df['date'].dt.day >= 15)) |
        ((df['date'].dt.month == 1) & (df['date'].dt.day <= 7))
    ).astype(int)
    
    # Process each year for Ramadan and CNY
    for _, fest_row in festive_df.iterrows():
        year = fest_row['Year']
        eid_date = fest_row['eid_date']
        cny_date = fest_row['cny_date']
        
        # Ramadan period (30 days before Eid)
        ramadan_start = eid_date - pd.Timedelta(days=ramadan_days_before)
        ramadan_mask = (df['date'] >= ramadan_start) & (df['date'] <= eid_date)
        df.loc[ramadan_mask, 'is_ramadan_month'] = 1
        
        # CNY period (15 days before/after)
        cny_start = cny_date - pd.Timedelta(days=cny_days_around)
        cny_end = cny_date + pd.Timedelta(days=cny_days_around)
        cny_mask = (df['date'] >= cny_start) & (df['date'] <= cny_end)
        df.loc[cny_mask, 'is_cny_month'] = 1
    
    return df


# =============================================================================
# MACRO FEATURES
# =============================================================================

def add_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived macro features.
    
    Features added (from existing macro columns):
    - m0_yoy_pct: Year-over-year % change in M0
    - m1_yoy_pct: Year-over-year % change in M1
    - motorbike_yoy_pct: Year-over-year % change in motorbike sales
    - bi7drr_diff: Month-over-month change in interest rate
    - inflation_diff: Month-over-month change in inflation
    - real_rate: bi7drr - inflation_rate
    
    Note: YoY calculations use 252 trading days as proxy for 1 year.
    """
    df = df.copy()
    
    # Ensure required columns exist
    required = ['m0', 'm1', 'motorbike_sales', 'bi7drr', 'inflation_rate', 'loan_growth']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required macro column: {col}")
    
    # -----------------------------
    # YEAR-OVER-YEAR GROWTH (252 trading days ~ 1 year)
    # -----------------------------
    
    # For forward-filled data, we calculate pct_change which captures when new values appear
    df['m0_yoy_pct'] = df['m0'].pct_change(periods=252) * 100
    df['m1_yoy_pct'] = df['m1'].pct_change(periods=252) * 100
    df['motorbike_yoy_pct'] = df['motorbike_sales'].pct_change(periods=252) * 100
    
    # -----------------------------
    # MONTH-OVER-MONTH DIFFERENCES (21 trading days ~ 1 month)
    # -----------------------------
    
    df['bi7drr_diff'] = df['bi7drr'].diff(periods=21)
    df['inflation_diff'] = df['inflation_rate'].diff(periods=21)
    
    # -----------------------------
    # DERIVED: REAL INTEREST RATE
    # -----------------------------
    
    df['real_rate'] = df['bi7drr'] - df['inflation_rate']
    
    return df


# =============================================================================
# MAIN FEATURE ENGINEERING PIPELINE
# =============================================================================

def engineer_all_features(df: pd.DataFrame,
                          festive_df: pd.DataFrame,
                          include_macro: bool = True) -> pd.DataFrame:
    """
    Main feature engineering pipeline.
    
    Args:
        df: Master dataset from data_loader (BBCA + IHSG + raw macro)
        festive_df: Festive dates DataFrame
        include_macro: Whether to add macro features (for Exp B)
    
    Returns:
        DataFrame with all features added
    """
    print("Engineering features...")
    
    # Technical features (BBCA)
    print("  Adding technical features...")
    df = add_technical_features(df)
    
    # IHSG benchmark features
    print("  Adding IHSG benchmark features...")
    df = add_ihsg_features(df)
    
    # Festive seasonality features (dynamic)
    print("  Adding festive seasonality features...")
    df = add_festive_features_vectorized(df, festive_df)
    
    # Macro features (derived)
    if include_macro:
        print("  Adding macro derived features...")
        df = add_macro_features(df)
    
    # Drop rows with NaN (due to rolling calculations)
    initial_len = len(df)
    df = df.dropna()
    print(f"  Dropped {initial_len - len(df)} rows with NaN (rolling warmup)")
    
    print(f"  Final feature count: {len(df.columns)} columns")
    
    return df


def get_feature_columns(include_macro: bool = True) -> Dict[str, List[str]]:
    """
    Get feature column names grouped by category.
    
    Returns dict with keys: technical, ihsg_benchmark, festive, macro
    """
    features = {
        'technical': [
            'rsi_14', 'stoch_k_14', 'stoch_d_14', 'willr_14',
            'macd', 'macd_signal', 'macd_diff', 'adx_14',
            'atr_14', 'bbwidth_20', 'natr_14',
            'sma_20', 'sma_50', 'sma_200', 'sma_cross_50_200',
            'log_return', 'pct_change_5d',
            'obv', 'volume_sma_ratio_20'
        ],
        'ihsg_benchmark': [
            'ihsg_return_1d', 'ihsg_return_5d', 'ihsg_return_21d',
            'ihsg_rsi_14', 'ihsg_sma_200_distance', 'bbca_beta_rolling_60'
        ],
        'festive': [
            'is_ramadan_month', 'is_cny_month', 'is_xmas_newyear_period'
        ]
    }
    
    if include_macro:
        features['macro'] = [
            'inflation_rate', 'bi7drr', 'm0', 'm1', 'loan_growth',
            'm0_yoy_pct', 'm1_yoy_pct', 'motorbike_yoy_pct',
            'bi7drr_diff', 'inflation_diff', 'real_rate'
        ]
    
    return features


def get_all_feature_names(include_macro: bool = True) -> List[str]:
    """Get flat list of all feature names."""
    groups = get_feature_columns(include_macro)
    return [col for group in groups.values() for col in group]


if __name__ == "__main__":
    # Test feature engineering
    import sys
    sys.path.insert(0, '.')
    from data_loader import create_master_dataset, load_festive_dates
    
    # Load data
    master_df = create_master_dataset(
        start_date="2018-01-01",
        end_date="2025-12-31"
    )
    
    festive_df = load_festive_dates("general-info-data")
    
    # Engineer features
    featured_df = engineer_all_features(master_df, festive_df, include_macro=True)
    
    print("\n" + "="*50)
    print("Feature Summary:")
    print(f"Total rows: {len(featured_df)}")
    print(f"Total columns: {len(featured_df.columns)}")
    
    print("\n" + "="*50)
    print("Feature Groups:")
    groups = get_feature_columns(include_macro=True)
    for group_name, cols in groups.items():
        print(f"\n{group_name.upper()} ({len(cols)} features):")
        for col in cols:
            if col in featured_df.columns:
                print(f"  ✓ {col}")
            else:
                print(f"  ✗ {col} (MISSING)")
    
    print("\n" + "="*50)
    print("Sample festive flags:")
    festive_rows = featured_df[featured_df['is_ramadan_month'] == 1].head()
    print(f"Ramadan period samples:\n{festive_rows[['date', 'is_ramadan_month']].head()}")
    
    cny_rows = featured_df[featured_df['is_cny_month'] == 1].head()
    print(f"\nCNY period samples:\n{cny_rows[['date', 'is_cny_month']].head()}")
