"""
Data Loader Module
==================
Handles loading and preprocessing of all data sources:
- BBCA OHLCV (parquet)
- IHSG OHLCV (parquet)
- Macro indicators (CSV with d/m/yyyy format)
- Festive dates (CSV with yyyy-mm-dd format)

Critical: Implements release date logic to prevent look-ahead bias.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
from typing import Dict, Tuple, Optional
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_bbca_ohlcv(data_dir: str = "stock-data-scraped") -> pd.DataFrame:
    """
    Load BBCA OHLCV data from parquet.
    
    Columns: Date, Open, High, Low, Close, Volume
    """
    df = pd.read_parquet(Path(data_dir) / "bbca_ohlcv.parquet")
    
    # Standardize column names
    df = df.rename(columns={
        'Open_BBCA.JK': 'open',
        'High_BBCA.JK': 'high',
        'Low_BBCA.JK': 'low',
        'Close_BBCA.JK': 'close',
        'Volume_BBCA.JK': 'volume',
        'Date': 'date'
    })
    
    # Ensure date column is datetime
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Keep only essential columns
    df = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
    
    return df


def load_ihsg_ohlcv(data_dir: str = "stock-data-scraped") -> pd.DataFrame:
    """
    Load IHSG index OHLCV data from parquet.
    
    Columns: Date, Open, High, Low, Close, Volume
    """
    df = pd.read_parquet(Path(data_dir) / "ihsg_ohlcv.parquet")
    
    # Standardize column names with ihsg_ prefix
    df = df.rename(columns={
        'Open_^JKSE': 'ihsg_open',
        'High_^JKSE': 'ihsg_high',
        'Low_^JKSE': 'ihsg_low',
        'Close_^JKSE': 'ihsg_close',
        'Volume_^JKSE': 'ihsg_volume',
        'Date': 'date'
    })
    
    # Ensure date column is datetime
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Keep only essential columns
    df = df[['date', 'ihsg_open', 'ihsg_high', 'ihsg_low', 'ihsg_close', 'ihsg_volume']].copy()
    
    return df


def load_macro_csv(filepath: str, value_col_name: str, dayfirst: bool = True) -> pd.DataFrame:
    """
    Load a macro indicator CSV file with proper date parsing.
    
    Args:
        filepath: Path to CSV file
        value_col_name: Name to give the value column
        dayfirst: If True, parse dates as d/m/yyyy (default for most macro files)
    
    Returns:
        DataFrame with 'date' and the named value column
    """
    df = pd.read_csv(filepath)
    
    # Parse date column
    df['date'] = pd.to_datetime(df['Date'], dayfirst=dayfirst)
    df[value_col_name] = df['Value'].astype(float)
    
    df = df[['date', value_col_name]].sort_values('date').reset_index(drop=True)
    
    return df


def add_release_date(df: pd.DataFrame, lag_days: int, value_col: str) -> pd.DataFrame:
    """
    Add release_date column to macro data.
    
    The release_date is when the data becomes publicly available,
    which is lag_days after the reporting period.
    
    Args:
        df: DataFrame with 'date' column (reporting date)
        lag_days: Days after reporting period when data is released
        value_col: Name of value column (for validation)
    
    Returns:
        DataFrame with added 'release_date' column
    """
    df = df.copy()
    df['release_date'] = df['date'] + timedelta(days=lag_days)
    return df


def load_all_macro_data(data_dir: str = "general-info-data", 
                        release_lags: Optional[Dict[str, int]] = None) -> Dict[str, pd.DataFrame]:
    """
    Load all 6 macro indicator files with release date logic.
    
    Returns dict with keys: inflation, interest_rate, m0, m1, motorbike_sales, loan_growth
    """
    if release_lags is None:
        release_lags = {
            'inflation': 7,
            'interest_rate': 0,  # Use as-is
            'm0': 14,
            'm1': 14,
            'motorbike_sales': 14,
            'loan_growth': 14
        }
    
    data_dir = Path(data_dir)
    
    macro_files = {
        'inflation': ('inflationrate2015.csv', 'inflation_rate'),
        'interest_rate': ('interestrate2015.csv', 'bi7drr'),
        'm0': ('moneysupplym02015.csv', 'm0'),
        'm1': ('moneysupplym12015.csv', 'm1'),
        'motorbike_sales': ('motorbikesales2015.csv', 'motorbike_sales'),
        'loan_growth': ('loangrowth2015.csv', 'loan_growth')
    }
    
    macro_data = {}
    
    for key, (filename, col_name) in macro_files.items():
        df = load_macro_csv(data_dir / filename, col_name, dayfirst=True)
        df = add_release_date(df, release_lags[key], col_name)
        macro_data[key] = df
    
    return macro_data


def load_festive_dates(data_dir: str = "general-info-data") -> pd.DataFrame:
    """
    Load festive dates CSV.
    
    Columns: Year, Chinese New Year, Eid al-Fitr (Earliest), Christmas
    Note: Eid dates may have '*' suffix to remove
    """
    filepath = Path(data_dir) / "festive-dates.csv"
    df = pd.read_csv(filepath)
    
    # Clean Eid dates (remove * suffix)
    df['Eid al-Fitr (Earliest)'] = df['Eid al-Fitr (Earliest)'].str.replace('*', '', regex=False)
    
    # Parse dates
    df['cny_date'] = pd.to_datetime(df['Chinese New Year'])
    df['eid_date'] = pd.to_datetime(df['Eid al-Fitr (Earliest)'])
    df['xmas_date'] = pd.to_datetime(df['Christmas'])
    
    df = df[['Year', 'cny_date', 'eid_date', 'xmas_date']].copy()
    
    return df


def merge_macro_to_daily(daily_df: pd.DataFrame, 
                         macro_df: pd.DataFrame, 
                         value_col: str) -> pd.DataFrame:
    """
    Merge macro data to daily OHLCV using release date logic.
    
    For each trading date, uses the most recent macro value where
    release_date <= trading_date, then forward fills.
    
    Args:
        daily_df: Daily OHLCV data with 'date' column
        macro_df: Macro data with 'date', 'release_date', and value column
        value_col: Name of value column to merge
    
    Returns:
        daily_df with new value_col column added
    """
    daily_df = daily_df.copy()
    
    # Create mapping: for each release_date, what is the value
    macro_df = macro_df.sort_values('release_date')
    
    # Initialize column
    daily_df[value_col] = np.nan
    
    # For efficiency, use merge_asof (backward merge)
    # This finds the most recent release_date <= each trading date
    merged = pd.merge_asof(
        daily_df[['date']].sort_values('date'),
        macro_df[['release_date', value_col]].rename(columns={'release_date': 'date'}),
        on='date',
        direction='backward'
    )
    
    daily_df = daily_df.sort_values('date').reset_index(drop=True)
    daily_df[value_col] = merged[value_col].values
    
    # Forward fill any remaining NaN at the start
    daily_df[value_col] = daily_df[value_col].ffill()
    
    return daily_df


def create_master_dataset(start_date: str = "2018-01-01",
                          end_date: str = "2025-12-31",
                          stock_data_dir: str = "stock-data-scraped",
                          macro_data_dir: str = "general-info-data",
                          release_lags: Optional[Dict[str, int]] = None) -> pd.DataFrame:
    """
    Create the master daily dataset with BBCA, IHSG, and all macro indicators.
    
    This is the main entry point for data loading.
    
    Args:
        start_date: Start date for filtering (inclusive)
        end_date: End date for filtering (inclusive)
        stock_data_dir: Path to stock data parquet files
        macro_data_dir: Path to macro CSV files
        release_lags: Dict of release lag days per macro indicator
    
    Returns:
        Master DataFrame with columns:
        - date, open, high, low, close, volume (BBCA)
        - ihsg_open, ihsg_high, ihsg_low, ihsg_close, ihsg_volume
        - inflation_rate, bi7drr, m0, m1, motorbike_sales, loan_growth
    """
    print("Loading BBCA OHLCV...")
    bbca_df = load_bbca_ohlcv(stock_data_dir)
    
    print("Loading IHSG OHLCV...")
    ihsg_df = load_ihsg_ohlcv(stock_data_dir)
    
    # Merge BBCA and IHSG on date
    print("Merging BBCA and IHSG...")
    master_df = pd.merge(bbca_df, ihsg_df, on='date', how='inner')
    
    # Filter date range
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    master_df = master_df[(master_df['date'] >= start_dt) & (master_df['date'] <= end_dt)]
    master_df = master_df.sort_values('date').reset_index(drop=True)
    
    print(f"Date range: {master_df['date'].min()} to {master_df['date'].max()}")
    print(f"Trading days: {len(master_df)}")
    
    # Load and merge macro data
    print("Loading macro data with release date logic...")
    macro_data = load_all_macro_data(macro_data_dir, release_lags)
    
    for key, macro_df in macro_data.items():
        value_col = macro_df.columns[1]  # The value column (not date)
        print(f"  Merging {key} ({value_col})...")
        master_df = merge_macro_to_daily(master_df, macro_df, value_col)
    
    # Load festive dates (will be used in feature engineering)
    print("Loading festive dates...")
    # Note: festive_df loaded separately, not stored in attrs to avoid DataFrame comparison issues
    
    # Report null counts
    null_counts = master_df.isnull().sum()
    if null_counts.any():
        print("\nNull value counts:")
        print(null_counts[null_counts > 0])
    
    print(f"\nMaster dataset shape: {master_df.shape}")
    
    return master_df


def validate_no_lookahead(master_df: pd.DataFrame, 
                          macro_data: Dict[str, pd.DataFrame]) -> bool:
    """
    Validate that no look-ahead bias exists in the merged data.
    
    For each trading date, verify that the macro value used was
    actually available (released) on or before that date.
    
    Returns True if validation passes, raises AssertionError otherwise.
    """
    print("Validating no look-ahead bias...")
    
    for key, macro_df in macro_data.items():
        value_col = macro_df.columns[1]
        
        # For each unique value in master_df, check it was released before use
        for _, row in master_df.iterrows():
            trading_date = row['date']
            used_value = row.get(value_col)
            
            if pd.isna(used_value):
                continue
            
            # Find the release date for this value
            match = macro_df[macro_df[value_col] == used_value]
            if len(match) > 0:
                release_date = match['release_date'].min()
                assert release_date <= trading_date, \
                    f"Look-ahead bias detected! {key}={used_value} released {release_date} but used on {trading_date}"
    
    print("✓ No look-ahead bias detected")
    return True


if __name__ == "__main__":
    # Test the data loader
    master_df = create_master_dataset(
        start_date="2018-01-01",
        end_date="2025-12-31"
    )
    
    print("\n" + "="*50)
    print("Sample data (first 5 rows):")
    print(master_df.head())
    
    print("\n" + "="*50)
    print("Sample data (last 5 rows):")
    print(master_df.tail())
    
    print("\n" + "="*50)
    print("Data types:")
    print(master_df.dtypes)
