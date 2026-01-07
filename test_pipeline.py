"""
End-to-End Pipeline Test
========================
Quick test script to verify the full pipeline works.
Runs a simplified version of the experiments.
"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
import numpy as np
from pathlib import Path

# Import all modules
from data_loader import create_master_dataset, load_festive_dates
from feature_engineering import engineer_all_features, get_feature_columns
from tbm_labels import generate_tbm_labels, generate_primary_target, TBMMode, get_label_distribution
from models import run_walk_forward_experiment, WalkForwardConfig, ModelConfig
from evaluation import create_full_report, print_report, compute_strategy_returns, compute_financial_metrics


def run_quick_test():
    """Run a quick end-to-end test of the pipeline."""
    
    print("="*70)
    print("END-TO-END PIPELINE TEST")
    print("="*70)
    
    # 1. Load Data
    print("\n[1/6] Loading data...")
    master_df = create_master_dataset(
        start_date="2018-01-01",
        end_date="2025-12-31",
        stock_data_dir="stock-data-scraped",
        macro_data_dir="general-info-data"
    )
    festive_df = load_festive_dates("general-info-data")
    print(f"✓ Data loaded: {len(master_df)} trading days")
    
    # 2. Feature Engineering
    print("\n[2/6] Engineering features...")
    featured_df = engineer_all_features(master_df, festive_df, include_macro=True)
    print(f"✓ Features engineered: {len(featured_df.columns)} columns")
    
    # 3. Generate Targets
    print("\n[3/6] Generating targets...")
    featured_df = generate_primary_target(featured_df)
    featured_df = generate_tbm_labels(featured_df, mode=TBMMode.POSITION)
    
    primary_dist = get_label_distribution(featured_df, 'primary_target')
    tbm_dist = get_label_distribution(featured_df, 'tbm_label')
    print(f"✓ Primary target: {primary_dist['class_1']} up / {primary_dist['class_0']} down")
    print(f"✓ TBM labels: {tbm_dist['class_1']} profitable / {tbm_dist['class_0']} unprofitable")
    
    # 4. Get Feature Columns (Quantamental = all)
    print("\n[4/6] Preparing feature sets...")
    feature_groups = get_feature_columns(include_macro=True)
    all_features = [col for group in feature_groups.values() for col in group]
    print(f"✓ Total features: {len(all_features)}")
    
    # 5. Run Walk-Forward (Quick test with fewer folds)
    print("\n[5/6] Running walk-forward validation (quick test)...")
    
    # Use shorter config for testing
    wf_config = WalkForwardConfig(
        embargo_days=21,
        test_window_days=63,
        min_train_days=504
    )
    
    results = run_walk_forward_experiment(
        df=featured_df,
        feature_cols=all_features,
        wf_config=wf_config,
        verbose=False  # Quiet mode for test
    )
    
    print(f"✓ Walk-forward completed: {len(results)} predictions across {results['fold'].nunique()} folds")
    
    # 6. Evaluate Results
    print("\n[6/6] Evaluating results...")
    report = create_full_report(
        results_df=results,
        experiment_name="Quick Test (B2: Position + Macro)"
    )
    
    print("\n" + "="*70)
    print("QUICK TEST RESULTS")
    print("="*70)
    
    # Print key metrics
    print(f"\nMeta Model:")
    print(f"  Accuracy: {report['meta_model']['accuracy']:.3f}")
    print(f"  F1 (Class 1): {report['meta_model']['f1_class1']:.3f}")
    print(f"  ROC-AUC: {report['meta_model'].get('roc_auc', 'N/A')}")
    
    print(f"\nStrategy Performance:")
    strat = report['strategy_metrics']
    bench = report['benchmark_metrics']
    print(f"  Total Return: {strat['total_return']:.2%} (vs {bench['total_return']:.2%} buy-hold)")
    print(f"  Sharpe Ratio: {strat['sharpe_ratio']:.2f} (vs {bench['sharpe_ratio']:.2f} buy-hold)")
    print(f"  Max Drawdown: {strat['max_drawdown']:.2%}")
    print(f"  Win Rate: {strat['win_rate']:.2%}")
    print(f"  N Trades: {strat['n_trades']}")
    
    print("\n" + "="*70)
    print("✅ END-TO-END TEST PASSED!")
    print("="*70)
    
    return True


if __name__ == "__main__":
    success = run_quick_test()
    sys.exit(0 if success else 1)
