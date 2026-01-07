"""
SHAP Analysis Module
====================
Feature importance analysis using SHAP (SHapley Additive exPlanations).

Key capabilities:
- Raw SHAP value computation for XGBoost models
- Group-normalized feature importance (fair comparison across feature groups)
- Summary plots and bar charts
- Comparison of feature importance across experiments

Groups:
- Technical (19 features)
- IHSG Benchmark (6 features)
- Festive (3 features)
- Macro (11 features)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier


# =============================================================================
# FEATURE GROUP DEFINITIONS
# =============================================================================

def get_feature_groups(include_macro: bool = True) -> Dict[str, List[str]]:
    """
    Get feature column names grouped by category.
    
    Returns dict with keys: technical, ihsg_benchmark, festive, macro
    """
    groups = {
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
        groups['macro'] = [
            'inflation_rate', 'bi7drr', 'm0', 'm1', 'loan_growth',
            'm0_yoy_pct', 'm1_yoy_pct', 'motorbike_yoy_pct',
            'bi7drr_diff', 'inflation_diff', 'real_rate'
        ]
    
    return groups


def get_feature_to_group_mapping(include_macro: bool = True) -> Dict[str, str]:
    """
    Create mapping from feature name to group name.
    """
    groups = get_feature_groups(include_macro)
    mapping = {}
    for group_name, features in groups.items():
        for feature in features:
            mapping[feature] = group_name
    
    # Add meta-features (from primary model output)
    mapping['primary_pred'] = 'meta_features'
    mapping['primary_proba'] = 'meta_features'
    
    return mapping


# =============================================================================
# SHAP VALUE COMPUTATION
# =============================================================================

def compute_shap_values(model: XGBClassifier,
                        X: pd.DataFrame,
                        sample_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Compute SHAP values for a trained XGBoost model.
    
    Args:
        model: Trained XGBClassifier
        X: Feature matrix (must have same columns as training)
        sample_size: If provided, sample this many rows for faster computation
    
    Returns:
        (shap_values, expected_value, feature_names)
    """
    if sample_size and len(X) > sample_size:
        X = X.sample(n=sample_size, random_state=42)
    
    # Use TreeExplainer for XGBoost
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    return shap_values, explainer.expected_value, list(X.columns)


def compute_feature_importance(shap_values: np.ndarray,
                               feature_names: List[str]) -> pd.DataFrame:
    """
    Compute mean absolute SHAP value per feature.
    
    Args:
        shap_values: SHAP values array (n_samples, n_features)
        feature_names: List of feature names
    
    Returns:
        DataFrame with feature importance sorted descending
    """
    # Mean absolute SHAP value
    importance = np.abs(shap_values).mean(axis=0)
    
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    })
    
    return df.sort_values('importance', ascending=False).reset_index(drop=True)


def compute_group_importance(importance_df: pd.DataFrame,
                             include_macro: bool = True) -> pd.DataFrame:
    """
    Aggregate importance by feature group.
    
    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        include_macro: Whether macro features are included
    
    Returns:
        DataFrame with group-level importance
    """
    mapping = get_feature_to_group_mapping(include_macro)
    
    # Map features to groups
    importance_df = importance_df.copy()
    importance_df['group'] = importance_df['feature'].map(mapping)
    importance_df['group'] = importance_df['group'].fillna('other')
    
    # Aggregate by group
    group_importance = importance_df.groupby('group').agg({
        'importance': ['sum', 'mean', 'count']
    }).reset_index()
    
    group_importance.columns = ['group', 'total_importance', 'mean_importance', 'n_features']
    
    # Normalized importance (per feature)
    group_importance['normalized_importance'] = (
        group_importance['total_importance'] / group_importance['n_features']
    )
    
    return group_importance.sort_values('normalized_importance', ascending=False)


def compute_group_normalized_importance(importance_df: pd.DataFrame,
                                        include_macro: bool = True) -> pd.DataFrame:
    """
    Compute group-normalized importance with feature-level detail.
    
    This normalizes each feature's importance by the number of features in its group,
    making comparison across groups fairer.
    
    Returns:
        DataFrame with feature, group, raw_importance, normalized_importance
    """
    mapping = get_feature_to_group_mapping(include_macro)
    groups = get_feature_groups(include_macro)
    groups['meta_features'] = ['primary_pred', 'primary_proba']
    
    # Get group sizes
    group_sizes = {name: len(features) for name, features in groups.items()}
    
    # Add normalized importance
    df = importance_df.copy()
    df['group'] = df['feature'].map(mapping).fillna('other')
    df['group_size'] = df['group'].map(group_sizes).fillna(1)
    df['normalized_importance'] = df['importance'] / df['group_size']
    
    return df.sort_values('normalized_importance', ascending=False)


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_shap_summary(shap_values: np.ndarray,
                      X: pd.DataFrame,
                      max_display: int = 20,
                      title: str = "SHAP Summary Plot",
                      save_path: Optional[str] = None):
    """
    Create SHAP summary plot.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X, max_display=max_display, show=False, plot_type="bar")
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_feature_importance_bar(importance_df: pd.DataFrame,
                                top_n: int = 20,
                                title: str = "Feature Importance",
                                save_path: Optional[str] = None):
    """
    Create horizontal bar chart of feature importance.
    """
    df = importance_df.head(top_n)
    
    plt.figure(figsize=(10, 8))
    
    # Color by group
    mapping = get_feature_to_group_mapping(include_macro=True)
    colors = {
        'technical': '#2ecc71',
        'ihsg_benchmark': '#3498db',
        'festive': '#e74c3c',
        'macro': '#9b59b6',
        'meta_features': '#f39c12',
        'other': '#95a5a6'
    }
    
    df['group'] = df['feature'].map(mapping).fillna('other')
    df['color'] = df['group'].map(colors)
    
    plt.barh(range(len(df)), df['importance'], color=df['color'])
    plt.yticks(range(len(df)), df['feature'])
    plt.xlabel('Mean |SHAP Value|')
    plt.title(title)
    plt.gca().invert_yaxis()
    
    # Add legend
    for group, color in colors.items():
        if group in df['group'].values:
            plt.barh([], [], color=color, label=group)
    plt.legend(loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_group_importance(group_importance_df: pd.DataFrame,
                          title: str = "Group-Normalized Feature Importance",
                          save_path: Optional[str] = None):
    """
    Create bar chart comparing group-normalized importance.
    """
    plt.figure(figsize=(10, 6))
    
    colors = {
        'technical': '#2ecc71',
        'ihsg_benchmark': '#3498db',
        'festive': '#e74c3c',
        'macro': '#9b59b6',
        'meta_features': '#f39c12',
        'other': '#95a5a6'
    }
    
    df = group_importance_df.copy()
    df['color'] = df['group'].map(colors)
    
    bars = plt.bar(df['group'], df['normalized_importance'], color=df['color'])
    
    plt.xlabel('Feature Group')
    plt.ylabel('Normalized Importance (per feature)')
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    
    # Add n_features labels
    for bar, n in zip(bars, df['n_features']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'n={int(n)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_group_comparison(experiments_importance: Dict[str, pd.DataFrame],
                          title: str = "Group Importance Comparison",
                          save_path: Optional[str] = None):
    """
    Compare group importance across multiple experiments.
    
    Args:
        experiments_importance: Dict mapping experiment name to group_importance DataFrame
    """
    # Prepare data for grouped bar chart
    all_data = []
    for exp_name, df in experiments_importance.items():
        df = df.copy()
        df['experiment'] = exp_name
        all_data.append(df)
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Pivot for grouped bars
    pivot = combined.pivot(index='group', columns='experiment', values='normalized_importance')
    
    plt.figure(figsize=(12, 6))
    pivot.plot(kind='bar', ax=plt.gca())
    
    plt.xlabel('Feature Group')
    plt.ylabel('Normalized Importance')
    plt.title(title)
    plt.legend(title='Experiment', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def analyze_shap(model: XGBClassifier,
                 X: pd.DataFrame,
                 experiment_name: str,
                 include_macro: bool = True,
                 output_dir: str = "outputs/shap",
                 sample_size: int = 500) -> Dict:
    """
    Full SHAP analysis for a single experiment.
    
    Args:
        model: Trained XGBoost model (meta model)
        X: Feature matrix used for predictions
        experiment_name: Name of experiment (for labeling)
        include_macro: Whether macro features are included
        output_dir: Directory to save plots
        sample_size: Sample size for SHAP computation
    
    Returns:
        Dict with importance DataFrames and analysis results
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"SHAP ANALYSIS: {experiment_name}")
    print(f"{'='*60}")
    
    # Compute SHAP values
    print("Computing SHAP values...")
    shap_values, expected_value, feature_names = compute_shap_values(
        model, X, sample_size=sample_size
    )
    
    # Feature importance
    print("Computing feature importance...")
    importance_df = compute_feature_importance(shap_values, feature_names)
    
    # Group importance
    group_importance_df = compute_group_importance(importance_df, include_macro)
    
    # Normalized importance
    normalized_df = compute_group_normalized_importance(importance_df, include_macro)
    
    # Print top features
    print(f"\nTop 10 Features (Raw Importance):")
    print(importance_df.head(10).to_string(index=False))
    
    print(f"\nGroup Importance (Normalized per feature):")
    print(group_importance_df.to_string(index=False))
    
    # Answer key question: Do macro features rank in top 10?
    top_10 = importance_df.head(10)['feature'].tolist()
    mapping = get_feature_to_group_mapping(include_macro)
    top_10_groups = [mapping.get(f, 'other') for f in top_10]
    
    macro_in_top_10 = sum(1 for g in top_10_groups if g == 'macro')
    print(f"\nMacro features in top 10: {macro_in_top_10}")
    if macro_in_top_10 > 0:
        macro_top_10 = [f for f, g in zip(top_10, top_10_groups) if g == 'macro']
        print(f"  Features: {macro_top_10}")
    
    # Generate plots
    print("\nGenerating plots...")
    
    exp_name_clean = experiment_name.replace(' ', '_').replace(':', '').replace('+', '_')
    
    # Summary plot
    plot_shap_summary(
        shap_values, X.head(sample_size),
        title=f"SHAP Summary: {experiment_name}",
        save_path=f"{output_dir}/{exp_name_clean}_summary.png"
    )
    
    # Feature importance bar
    plot_feature_importance_bar(
        importance_df,
        title=f"Feature Importance: {experiment_name}",
        save_path=f"{output_dir}/{exp_name_clean}_importance.png"
    )
    
    # Group importance
    plot_group_importance(
        group_importance_df,
        title=f"Group Importance: {experiment_name}",
        save_path=f"{output_dir}/{exp_name_clean}_groups.png"
    )
    
    # Save to CSV
    importance_df.to_csv(f"{output_dir}/{exp_name_clean}_feature_importance.csv", index=False)
    group_importance_df.to_csv(f"{output_dir}/{exp_name_clean}_group_importance.csv", index=False)
    normalized_df.to_csv(f"{output_dir}/{exp_name_clean}_normalized_importance.csv", index=False)
    
    print(f"Results saved to {output_dir}/")
    
    return {
        'feature_importance': importance_df,
        'group_importance': group_importance_df,
        'normalized_importance': normalized_df,
        'shap_values': shap_values,
        'expected_value': expected_value,
        'macro_in_top_10': macro_in_top_10
    }


if __name__ == "__main__":
    # Test SHAP analysis
    import sys
    sys.path.insert(0, '.')
    from data_loader import create_master_dataset, load_festive_dates
    from feature_engineering import engineer_all_features, get_feature_columns
    from tbm_labels import generate_tbm_labels, generate_primary_target, TBMMode
    from models import MetaLabelingPipeline, ModelConfig
    
    print("="*60)
    print("SHAP ANALYSIS MODULE TEST")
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
    
    # Fit a single pipeline for SHAP analysis
    print("\nFitting pipeline for SHAP analysis...")
    pipeline = MetaLabelingPipeline(
        primary_config=ModelConfig(),
        meta_config=ModelConfig()
    )
    
    # Use all data (for demonstration)
    valid_mask = ~(featured_df['primary_target'].isna() | featured_df['tbm_label'].isna())
    train_df = featured_df[valid_mask]
    
    pipeline.fit(
        X=train_df,
        primary_target=train_df['primary_target'],
        tbm_target=train_df['tbm_label'],
        feature_cols=feature_cols
    )
    
    # Prepare X for SHAP (with meta features)
    X_features = train_df[feature_cols].copy()
    predictions = pipeline.predict(train_df)
    X_features['primary_pred'] = predictions['primary_pred']
    X_features['primary_proba'] = predictions['primary_proba']
    
    # Run SHAP analysis
    results = analyze_shap(
        model=pipeline.meta_model,
        X=X_features,
        experiment_name="B2_Position_Macro",
        include_macro=True,
        output_dir="outputs/shap"
    )
