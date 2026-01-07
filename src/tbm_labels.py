"""
Triple Barrier Method (TBM) Label Generator
============================================
Implements the Triple Barrier Method for generating meta-labels.

The TBM defines three barriers:
1. Upper (Profit) Barrier: Price target achieved
2. Lower (Stop Loss) Barrier: Stop loss triggered  
3. Vertical (Time) Barrier: Maximum holding period reached

Labels:
- 1: Profit barrier touched first (successful trade)
- 0: Stop loss OR time barrier touched first (unsuccessful trade)

Modes:
- Swing: 5 trading days, dynamic barriers (1.5 * rolling_std_20)
- Position: 21 trading days, fixed 5% barriers
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from enum import Enum


class TBMMode(Enum):
    SWING = "swing"
    POSITION = "position"


def compute_rolling_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """
    Compute rolling standard deviation of returns.
    
    Args:
        close: Close price series
        window: Rolling window size
    
    Returns:
        Rolling std of log returns
    """
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(window=window).std()


def get_barrier_params(mode: TBMMode) -> dict:
    """
    Get barrier parameters for a given mode.
    
    Returns:
        dict with vertical_days, dynamic_barriers, profit_mult/profit_pct, stop_mult/stop_pct
    """
    if mode == TBMMode.SWING:
        return {
            'vertical_days': 5,  # trading days
            'dynamic_barriers': True,
            'barrier_multiplier': 1.5,  # 1.5 * rolling_std_20
            'rolling_window': 20
        }
    elif mode == TBMMode.POSITION:
        return {
            'vertical_days': 21,  # trading days
            'dynamic_barriers': False,
            'profit_pct': 0.05,  # 5%
            'stop_pct': 0.05  # 5%
        }
    else:
        raise ValueError(f"Unknown TBM mode: {mode}")


def compute_tbm_label_single(close_prices: np.ndarray,
                              entry_idx: int,
                              vertical_days: int,
                              upper_barrier: float,
                              lower_barrier: float) -> Tuple[int, int, str]:
    """
    Compute TBM label for a single entry point.
    
    Args:
        close_prices: Array of close prices
        entry_idx: Index of entry point
        vertical_days: Max holding period in trading days
        upper_barrier: Price level for profit (absolute)
        lower_barrier: Price level for stop loss (absolute)
    
    Returns:
        (label, exit_idx, exit_reason)
        - label: 1 if profit barrier hit first, 0 otherwise
        - exit_idx: Index where exit occurred
        - exit_reason: 'profit', 'stop', or 'time'
    """
    entry_price = close_prices[entry_idx]
    max_idx = min(entry_idx + vertical_days, len(close_prices) - 1)
    
    for i in range(entry_idx + 1, max_idx + 1):
        current_price = close_prices[i]
        
        # Check profit barrier (upper)
        if current_price >= upper_barrier:
            return 1, i, 'profit'
        
        # Check stop loss barrier (lower)
        if current_price <= lower_barrier:
            return 0, i, 'stop'
    
    # Time barrier reached (vertical barrier)
    return 0, max_idx, 'time'


def generate_tbm_labels(df: pd.DataFrame,
                        mode: TBMMode = TBMMode.SWING,
                        close_col: str = 'close') -> pd.DataFrame:
    """
    Generate Triple Barrier Method labels for the entire dataset.
    
    Args:
        df: DataFrame with close prices
        mode: TBMMode.SWING or TBMMode.POSITION
        close_col: Name of close price column
    
    Returns:
        DataFrame with added columns:
        - tbm_label: 1 (profit) or 0 (stop/time)
        - tbm_exit_idx: Index where trade exited
        - tbm_exit_reason: 'profit', 'stop', or 'time'
        - tbm_upper_barrier: Upper barrier price used
        - tbm_lower_barrier: Lower barrier price used
        - tbm_return: Actual return from entry to exit
    """
    df = df.copy().reset_index(drop=True)
    params = get_barrier_params(mode)
    
    close = df[close_col].values
    n = len(close)
    vertical_days = params['vertical_days']
    
    # Initialize output arrays
    labels = np.full(n, np.nan)
    exit_idxs = np.full(n, np.nan)
    exit_reasons = np.full(n, '', dtype=object)
    upper_barriers = np.full(n, np.nan)
    lower_barriers = np.full(n, np.nan)
    returns = np.full(n, np.nan)
    
    # Compute dynamic barriers if needed
    if params['dynamic_barriers']:
        rolling_std = compute_rolling_volatility(df[close_col], params['rolling_window'])
        rolling_std = rolling_std.values
    
    # Process each potential entry point
    for i in range(n - vertical_days):  # Skip last vertical_days rows
        entry_price = close[i]
        
        if params['dynamic_barriers']:
            # Dynamic barriers: 1.5 * rolling_std * entry_price
            if np.isnan(rolling_std[i]):
                continue
            barrier_width = params['barrier_multiplier'] * rolling_std[i] * entry_price
            upper_barrier = entry_price + barrier_width
            lower_barrier = entry_price - barrier_width
        else:
            # Fixed percentage barriers
            upper_barrier = entry_price * (1 + params['profit_pct'])
            lower_barrier = entry_price * (1 - params['stop_pct'])
        
        # Store barrier levels
        upper_barriers[i] = upper_barrier
        lower_barriers[i] = lower_barrier
        
        # Compute label
        label, exit_idx, reason = compute_tbm_label_single(
            close, i, vertical_days, upper_barrier, lower_barrier
        )
        
        labels[i] = label
        exit_idxs[i] = exit_idx
        exit_reasons[i] = reason
        
        # Compute actual return
        if exit_idx < n:
            exit_price = close[int(exit_idx)]
            returns[i] = (exit_price - entry_price) / entry_price
    
    # Add columns to dataframe
    df['tbm_label'] = labels
    df['tbm_exit_idx'] = exit_idxs
    df['tbm_exit_reason'] = exit_reasons
    df['tbm_upper_barrier'] = upper_barriers
    df['tbm_lower_barrier'] = lower_barriers
    df['tbm_return'] = returns
    
    return df


def generate_primary_target(df: pd.DataFrame, close_col: str = 'close') -> pd.DataFrame:
    """
    Generate primary model target: next day direction.
    
    Target = 1 if Close(t+1) > Close(t), else 0
    
    Args:
        df: DataFrame with close prices
        close_col: Name of close price column
    
    Returns:
        DataFrame with added 'primary_target' column
    """
    df = df.copy()
    
    # Next day return
    next_return = df[close_col].shift(-1) / df[close_col] - 1
    
    # Binary target: 1 if positive return, else 0
    df['primary_target'] = (next_return > 0).astype(int)
    
    # Last row will be NaN (no next day)
    df.loc[df.index[-1], 'primary_target'] = np.nan
    
    return df


def get_label_distribution(df: pd.DataFrame, 
                           label_col: str = 'tbm_label') -> dict:
    """
    Get distribution of labels for analysis.
    
    Returns:
        dict with counts and percentages
    """
    valid = df[label_col].dropna()
    total = len(valid)
    
    if total == 0:
        return {'total': 0, 'class_0': 0, 'class_1': 0}
    
    class_1 = (valid == 1).sum()
    class_0 = (valid == 0).sum()
    
    return {
        'total': total,
        'class_0': class_0,
        'class_1': class_1,
        'class_0_pct': class_0 / total * 100,
        'class_1_pct': class_1 / total * 100,
        'imbalance_ratio': class_0 / class_1 if class_1 > 0 else np.inf
    }


def get_exit_reason_distribution(df: pd.DataFrame) -> dict:
    """
    Get distribution of exit reasons.
    """
    valid = df[df['tbm_exit_reason'] != '']
    
    if len(valid) == 0:
        return {}
    
    counts = valid['tbm_exit_reason'].value_counts().to_dict()
    total = sum(counts.values())
    
    return {
        reason: {'count': count, 'pct': count/total*100}
        for reason, count in counts.items()
    }


if __name__ == "__main__":
    # Test TBM label generation
    import sys
    sys.path.insert(0, '.')
    from data_loader import create_master_dataset, load_festive_dates
    from feature_engineering import engineer_all_features
    
    # Load and prepare data
    master_df = create_master_dataset(
        start_date="2018-01-01",
        end_date="2025-12-31"
    )
    festive_df = load_festive_dates("general-info-data")
    featured_df = engineer_all_features(master_df, festive_df, include_macro=True)
    
    print("\n" + "="*60)
    print("TRIPLE BARRIER METHOD LABEL GENERATION")
    print("="*60)
    
    # Generate primary target
    print("\n--- Primary Target (Next Day Direction) ---")
    featured_df = generate_primary_target(featured_df)
    primary_dist = get_label_distribution(featured_df, 'primary_target')
    print(f"Total: {primary_dist['total']}")
    print(f"Up days (1): {primary_dist['class_1']} ({primary_dist['class_1_pct']:.1f}%)")
    print(f"Down days (0): {primary_dist['class_0']} ({primary_dist['class_0_pct']:.1f}%)")
    
    # Generate TBM labels - SWING mode
    print("\n--- TBM Labels: SWING Mode (5 days, dynamic barriers) ---")
    swing_df = generate_tbm_labels(featured_df.copy(), mode=TBMMode.SWING)
    swing_dist = get_label_distribution(swing_df, 'tbm_label')
    print(f"Total: {swing_dist['total']}")
    print(f"Profitable (1): {swing_dist['class_1']} ({swing_dist['class_1_pct']:.1f}%)")
    print(f"Unprofitable (0): {swing_dist['class_0']} ({swing_dist['class_0_pct']:.1f}%)")
    
    exit_dist = get_exit_reason_distribution(swing_df)
    print("Exit reasons:")
    for reason, stats in exit_dist.items():
        print(f"  {reason}: {stats['count']} ({stats['pct']:.1f}%)")
    
    # Generate TBM labels - POSITION mode
    print("\n--- TBM Labels: POSITION Mode (21 days, 5% fixed barriers) ---")
    position_df = generate_tbm_labels(featured_df.copy(), mode=TBMMode.POSITION)
    position_dist = get_label_distribution(position_df, 'tbm_label')
    print(f"Total: {position_dist['total']}")
    print(f"Profitable (1): {position_dist['class_1']} ({position_dist['class_1_pct']:.1f}%)")
    print(f"Unprofitable (0): {position_dist['class_0']} ({position_dist['class_0_pct']:.1f}%)")
    
    exit_dist = get_exit_reason_distribution(position_df)
    print("Exit reasons:")
    for reason, stats in exit_dist.items():
        print(f"  {reason}: {stats['count']} ({stats['pct']:.1f}%)")
    
    # Show sample labels
    print("\n--- Sample TBM Labels (Position Mode) ---")
    sample = position_df[['date', 'close', 'tbm_label', 'tbm_exit_reason', 
                          'tbm_return', 'tbm_upper_barrier', 'tbm_lower_barrier']].dropna().head(10)
    print(sample.to_string())
