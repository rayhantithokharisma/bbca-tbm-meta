"""
Evaluation Module
=================
Comprehensive evaluation framework for the meta-labeling strategy.

ML Metrics:
- Precision, Recall, F1-Score (focus on class 1)
- ROC-AUC, Accuracy

Financial Metrics:
- Cumulative Returns
- Sharpe Ratio (annualized)
- Maximum Drawdown
- Win Rate

Regime Analysis:
- COVID period (2020) vs Normal periods
- Bull vs Bear market (IHSG 200-day SMA)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    accuracy_score, roc_auc_score, confusion_matrix,
    classification_report
)


# =============================================================================
# ML METRICS
# =============================================================================

def compute_ml_metrics(y_true: np.ndarray, 
                       y_pred: np.ndarray,
                       y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for ROC-AUC)
    
    Returns:
        Dict with precision, recall, f1, accuracy, roc_auc
    """
    # Filter out NaN values
    valid_mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true = np.array(y_true)[valid_mask].astype(int)
    y_pred = np.array(y_pred)[valid_mask].astype(int)
    
    if len(y_true) == 0:
        return {'error': 'No valid samples'}
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_class1': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'recall_class1': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_class1': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'precision_class0': precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'recall_class0': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        'f1_class0': f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        'n_samples': len(y_true),
        'n_class1_true': (y_true == 1).sum(),
        'n_class1_pred': (y_pred == 1).sum()
    }
    
    # ROC-AUC requires probabilities
    if y_proba is not None:
        y_proba = np.array(y_proba)[valid_mask]
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['roc_auc'] = np.nan
    
    return metrics


def get_confusion_matrix_metrics(y_true: np.ndarray, 
                                  y_pred: np.ndarray) -> Dict[str, int]:
    """
    Get confusion matrix components.
    
    Returns:
        Dict with TP, TN, FP, FN
    """
    valid_mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true = np.array(y_true)[valid_mask].astype(int)
    y_pred = np.array(y_pred)[valid_mask].astype(int)
    
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'TN': cm[0, 0],
        'FP': cm[0, 1],
        'FN': cm[1, 0],
        'TP': cm[1, 1]
    }


# =============================================================================
# FINANCIAL METRICS
# =============================================================================

def compute_strategy_returns(results_df: pd.DataFrame,
                             signal_col: str = 'final_signal',
                             close_col: str = 'close') -> pd.DataFrame:
    """
    Compute strategy returns based on signals.
    
    Strategy: Long when signal=1, flat when signal=0.
    
    Args:
        results_df: DataFrame with signals and close prices
        signal_col: Column with trading signals (0/1)
        close_col: Column with close prices
    
    Returns:
        DataFrame with added return columns
    """
    df = results_df.copy()
    
    # Daily market return (buy and hold)
    df['market_return'] = df[close_col].pct_change()
    
    # Strategy return: market return * signal (lagged by 1 day)
    # Signal at day t means we enter at close of day t, 
    # and earn the return from t to t+1
    df['signal_lagged'] = df[signal_col].shift(1).fillna(0)
    df['strategy_return'] = df['market_return'] * df['signal_lagged']
    
    # Cumulative returns
    df['market_cumret'] = (1 + df['market_return']).cumprod() - 1
    df['strategy_cumret'] = (1 + df['strategy_return']).cumprod() - 1
    
    return df


def compute_financial_metrics(returns: pd.Series,
                               annualization_factor: int = 252) -> Dict[str, float]:
    """
    Compute financial performance metrics.
    
    Args:
        returns: Series of daily returns
        annualization_factor: Trading days per year
    
    Returns:
        Dict with Sharpe ratio, max drawdown, total return, win rate
    """
    returns = returns.dropna()
    
    if len(returns) == 0:
        return {'error': 'No returns data'}
    
    # Total return
    cumulative = (1 + returns).prod() - 1
    
    # Annualized metrics
    mean_return = returns.mean()
    std_return = returns.std()
    
    # Sharpe ratio (assuming risk-free rate = 0)
    if std_return > 0:
        sharpe = (mean_return / std_return) * np.sqrt(annualization_factor)
    else:
        sharpe = 0
    
    # Maximum drawdown
    cum_returns = (1 + returns).cumprod()
    rolling_max = cum_returns.expanding().max()
    drawdowns = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdowns.min()
    
    # Win rate
    n_trades = (returns != 0).sum()
    n_winning = (returns > 0).sum()
    win_rate = n_winning / n_trades if n_trades > 0 else 0
    
    # Profit factor
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    return {
        'total_return': cumulative,
        'annualized_return': mean_return * annualization_factor,
        'volatility': std_return * np.sqrt(annualization_factor),
        'sharpe_ratio': sharpe,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'n_trades': int(n_trades),
        'n_trading_days': len(returns)
    }


# =============================================================================
# REGIME ANALYSIS
# =============================================================================

def split_by_regime(results_df: pd.DataFrame,
                    covid_start: str = "2020-01-01",
                    covid_end: str = "2020-12-31") -> Dict[str, pd.DataFrame]:
    """
    Split results by market regime.
    
    Regimes:
    - COVID: Jan 2020 - Dec 2020
    - Normal: All other periods
    
    Returns:
        Dict with 'covid' and 'normal' DataFrames
    """
    df = results_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    covid_mask = (df['date'] >= covid_start) & (df['date'] <= covid_end)
    
    return {
        'covid': df[covid_mask],
        'normal': df[~covid_mask],
        'all': df
    }


def compute_metrics_by_regime(results_df: pd.DataFrame,
                               target_col: str = 'tbm_label',
                               pred_col: str = 'meta_pred',
                               proba_col: str = 'meta_proba') -> Dict[str, Dict]:
    """
    Compute metrics for each regime (COVID vs Normal).
    
    Returns:
        Dict with metrics for each regime
    """
    regimes = split_by_regime(results_df)
    
    metrics = {}
    
    for regime_name, regime_df in regimes.items():
        if len(regime_df) == 0:
            metrics[regime_name] = {'error': 'No data'}
            continue
        
        # ML metrics
        ml = compute_ml_metrics(
            regime_df[target_col].values,
            regime_df[pred_col].values,
            regime_df[proba_col].values if proba_col in regime_df.columns else None
        )
        
        # Financial metrics (need to compute returns first)
        regime_df = compute_strategy_returns(regime_df)
        fin = compute_financial_metrics(regime_df['strategy_return'])
        
        metrics[regime_name] = {
            'ml_metrics': ml,
            'financial_metrics': fin,
            'n_samples': len(regime_df)
        }
    
    return metrics


# =============================================================================
# COMPARISON FRAMEWORK
# =============================================================================

@dataclass
class ExperimentResult:
    """Container for experiment results."""
    name: str
    features: List[str]
    tbm_mode: str
    results_df: pd.DataFrame
    ml_metrics: Dict[str, float]
    financial_metrics: Dict[str, float]
    regime_metrics: Dict[str, Dict]


def compare_experiments(experiments: List[ExperimentResult]) -> pd.DataFrame:
    """
    Create comparison table across experiments.
    
    Args:
        experiments: List of ExperimentResult objects
    
    Returns:
        DataFrame comparing key metrics
    """
    rows = []
    
    for exp in experiments:
        row = {
            'Experiment': exp.name,
            'TBM Mode': exp.tbm_mode,
            'Features': '+'.join(exp.features),
            # ML Metrics
            'Precision (Class 1)': exp.ml_metrics.get('precision_class1', np.nan),
            'Recall (Class 1)': exp.ml_metrics.get('recall_class1', np.nan),
            'F1 (Class 1)': exp.ml_metrics.get('f1_class1', np.nan),
            'ROC-AUC': exp.ml_metrics.get('roc_auc', np.nan),
            # Financial Metrics
            'Total Return': exp.financial_metrics.get('total_return', np.nan),
            'Sharpe Ratio': exp.financial_metrics.get('sharpe_ratio', np.nan),
            'Max Drawdown': exp.financial_metrics.get('max_drawdown', np.nan),
            'Win Rate': exp.financial_metrics.get('win_rate', np.nan),
            # Sample info
            'N Samples': exp.ml_metrics.get('n_samples', np.nan)
        }
        rows.append(row)
    
    return pd.DataFrame(rows)


def create_full_report(results_df: pd.DataFrame,
                        experiment_name: str,
                        target_col: str = 'tbm_label',
                        pred_col: str = 'meta_pred',
                        proba_col: str = 'meta_proba',
                        signal_col: str = 'final_signal') -> Dict:
    """
    Create comprehensive evaluation report.
    
    Returns:
        Dict with all metrics and analysis
    """
    report = {
        'experiment': experiment_name,
        'overview': {
            'n_samples': len(results_df),
            'date_range': f"{results_df['date'].min()} to {results_df['date'].max()}",
            'n_folds': results_df['fold'].nunique() if 'fold' in results_df.columns else 1
        }
    }
    
    # Primary model metrics
    if 'primary_target' in results_df.columns:
        report['primary_model'] = compute_ml_metrics(
            results_df['primary_target'].values,
            results_df['primary_pred'].values,
            results_df['primary_proba'].values
        )
    
    # Meta model metrics
    report['meta_model'] = compute_ml_metrics(
        results_df[target_col].values,
        results_df[pred_col].values,
        results_df[proba_col].values
    )
    
    # Confusion matrix
    report['confusion_matrix'] = get_confusion_matrix_metrics(
        results_df[target_col].values,
        results_df[pred_col].values
    )
    
    # Financial metrics
    results_with_returns = compute_strategy_returns(results_df, signal_col)
    report['strategy_metrics'] = compute_financial_metrics(
        results_with_returns['strategy_return']
    )
    report['benchmark_metrics'] = compute_financial_metrics(
        results_with_returns['market_return']
    )
    
    # Regime analysis
    report['regime_analysis'] = compute_metrics_by_regime(
        results_df, target_col, pred_col, proba_col
    )
    
    return report


def print_report(report: Dict):
    """Pretty print evaluation report."""
    print("\n" + "="*70)
    print(f"EVALUATION REPORT: {report['experiment']}")
    print("="*70)
    
    # Overview
    print(f"\n{'─'*50}")
    print("OVERVIEW")
    print(f"{'─'*50}")
    for key, value in report['overview'].items():
        print(f"  {key}: {value}")
    
    # Primary Model
    if 'primary_model' in report:
        print(f"\n{'─'*50}")
        print("PRIMARY MODEL (Direction)")
        print(f"{'─'*50}")
        pm = report['primary_model']
        print(f"  Accuracy: {pm.get('accuracy', 'N/A'):.3f}")
        print(f"  Precision (Up): {pm.get('precision_class1', 'N/A'):.3f}")
        print(f"  Recall (Up): {pm.get('recall_class1', 'N/A'):.3f}")
        print(f"  F1 (Up): {pm.get('f1_class1', 'N/A'):.3f}")
    
    # Meta Model
    print(f"\n{'─'*50}")
    print("META MODEL (Trade Quality)")
    print(f"{'─'*50}")
    mm = report['meta_model']
    print(f"  Accuracy: {mm.get('accuracy', 'N/A'):.3f}")
    print(f"  Precision (Profitable): {mm.get('precision_class1', 'N/A'):.3f}")
    print(f"  Recall (Profitable): {mm.get('recall_class1', 'N/A'):.3f}")
    print(f"  F1 (Profitable): {mm.get('f1_class1', 'N/A'):.3f}")
    if 'roc_auc' in mm and not np.isnan(mm.get('roc_auc', np.nan)):
        print(f"  ROC-AUC: {mm['roc_auc']:.3f}")
    
    # Confusion Matrix
    print(f"\n  Confusion Matrix:")
    cm = report['confusion_matrix']
    print(f"    TP: {cm['TP']:>5}  FP: {cm['FP']:>5}")
    print(f"    FN: {cm['FN']:>5}  TN: {cm['TN']:>5}")
    
    # Financial Metrics
    print(f"\n{'─'*50}")
    print("FINANCIAL PERFORMANCE")
    print(f"{'─'*50}")
    strat = report['strategy_metrics']
    bench = report['benchmark_metrics']
    
    print(f"  {'Metric':<25} {'Strategy':>12} {'Benchmark':>12}")
    print(f"  {'-'*49}")
    print(f"  {'Total Return':<25} {strat['total_return']:>11.2%} {bench['total_return']:>11.2%}")
    print(f"  {'Sharpe Ratio':<25} {strat['sharpe_ratio']:>12.2f} {bench['sharpe_ratio']:>12.2f}")
    print(f"  {'Max Drawdown':<25} {strat['max_drawdown']:>11.2%} {bench['max_drawdown']:>11.2%}")
    print(f"  {'Win Rate':<25} {strat['win_rate']:>11.2%} {bench['win_rate']:>11.2%}")
    print(f"  {'N Trades':<25} {strat['n_trades']:>12} {bench['n_trades']:>12}")
    
    # Regime Analysis
    print(f"\n{'─'*50}")
    print("REGIME ANALYSIS")
    print(f"{'─'*50}")
    for regime_name, regime_data in report['regime_analysis'].items():
        if 'error' in regime_data:
            continue
        print(f"\n  {regime_name.upper()} Period:")
        print(f"    Samples: {regime_data['n_samples']}")
        if 'ml_metrics' in regime_data:
            ml = regime_data['ml_metrics']
            print(f"    Meta F1 (Class 1): {ml.get('f1_class1', 'N/A'):.3f}")
        if 'financial_metrics' in regime_data:
            fin = regime_data['financial_metrics']
            print(f"    Strategy Return: {fin.get('total_return', 0):.2%}")
            print(f"    Sharpe Ratio: {fin.get('sharpe_ratio', 0):.2f}")


if __name__ == "__main__":
    # Test evaluation module
    import sys
    sys.path.insert(0, '.')
    from data_loader import create_master_dataset, load_festive_dates
    from feature_engineering import engineer_all_features, get_feature_columns
    from tbm_labels import generate_tbm_labels, generate_primary_target, TBMMode
    from models import run_walk_forward_experiment, WalkForwardConfig
    
    print("="*60)
    print("EVALUATION MODULE TEST")
    print("="*60)
    
    # Load and prepare data
    print("\nLoading data...")
    master_df = create_master_dataset(start_date="2018-01-01", end_date="2025-12-31")
    festive_df = load_festive_dates("general-info-data")
    featured_df = engineer_all_features(master_df, festive_df, include_macro=True)
    
    # Generate targets
    featured_df = generate_primary_target(featured_df)
    featured_df = generate_tbm_labels(featured_df, mode=TBMMode.POSITION)
    
    # Get feature columns
    feature_groups = get_feature_columns(include_macro=True)
    feature_cols = [col for group in feature_groups.values() for col in group]
    
    # Run experiment
    print("\nRunning walk-forward experiment...")
    results = run_walk_forward_experiment(
        df=featured_df,
        feature_cols=feature_cols,
        wf_config=WalkForwardConfig(embargo_days=21, test_window_days=63, min_train_days=504),
        verbose=False
    )
    
    # Create and print report
    report = create_full_report(
        results_df=results,
        experiment_name="B2: Tech+IHSG+Festive+Macro (Position)"
    )
    
    print_report(report)
