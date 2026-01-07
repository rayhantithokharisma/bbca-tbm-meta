"""
Models Module
=============
Implements the two-stage Meta-Labeling pipeline:

Stage 1 - Primary Model (Direction):
    - XGBoost Classifier predicting next-day direction
    - Target: 1 if Close(t+1) > Close(t), else 0
    - Output: Side prediction (Long/Short)

Stage 2 - Meta Model (Filtering):
    - XGBoost Classifier predicting TBM label
    - Input: Features + Primary_Prediction + Primary_Probability
    - Target: TBM label (1=profit barrier hit, 0=stop/time)
    - Output: Trade confidence score

Walk-Forward Validation:
    - Expanding window with embargo period
    - No random shuffle (time series integrity)
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ModelConfig:
    """Configuration for XGBoost models."""
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.3
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"
    random_state: int = 42
    use_label_encoder: bool = False
    verbosity: int = 0


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    embargo_days: int = 21  # trading days
    test_window_days: int = 63  # ~3 months
    min_train_days: int = 504  # ~2 years


def create_xgb_classifier(config: ModelConfig = None) -> XGBClassifier:
    """Create an XGBoost classifier with specified config."""
    if config is None:
        config = ModelConfig()
    
    return XGBClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        objective=config.objective,
        eval_metric=config.eval_metric,
        random_state=config.random_state,
        use_label_encoder=config.use_label_encoder,
        verbosity=config.verbosity
    )


class MetaLabelingPipeline:
    """
    Two-stage Meta-Labeling pipeline.
    
    Stage 1: Primary model predicts direction
    Stage 2: Meta model predicts trade quality (filters primary signals)
    """
    
    def __init__(self, 
                 primary_config: ModelConfig = None,
                 meta_config: ModelConfig = None):
        """
        Initialize pipeline.
        
        Args:
            primary_config: Config for primary (direction) model
            meta_config: Config for meta (filter) model
        """
        self.primary_config = primary_config or ModelConfig()
        self.meta_config = meta_config or ModelConfig()
        
        self.primary_model = None
        self.meta_model = None
        self.is_fitted = False
        
    def fit(self,
            X: pd.DataFrame,
            primary_target: pd.Series,
            tbm_target: pd.Series,
            feature_cols: List[str]) -> 'MetaLabelingPipeline':
        """
        Fit both primary and meta models.
        
        Args:
            X: Feature matrix
            primary_target: Binary target for primary model (next day direction)
            tbm_target: Binary target for meta model (TBM labels)
            feature_cols: List of feature column names
        
        Returns:
            self
        """
        # Prepare data - drop rows with NaN targets
        valid_mask = ~(primary_target.isna() | tbm_target.isna())
        X_valid = X.loc[valid_mask, feature_cols]
        y_primary = primary_target.loc[valid_mask].astype(int)
        y_tbm = tbm_target.loc[valid_mask].astype(int)
        
        # Stage 1: Fit primary model
        self.primary_model = create_xgb_classifier(self.primary_config)
        self.primary_model.fit(X_valid, y_primary)
        
        # Get primary model predictions for meta model input
        primary_pred = self.primary_model.predict(X_valid)
        primary_proba = self.primary_model.predict_proba(X_valid)[:, 1]
        
        # Stage 2: Fit meta model with augmented features
        X_meta = X_valid.copy()
        X_meta['primary_pred'] = primary_pred
        X_meta['primary_proba'] = primary_proba
        
        self.meta_model = create_xgb_classifier(self.meta_config)
        self.meta_model.fit(X_meta, y_tbm)
        
        self.feature_cols = feature_cols
        self.is_fitted = True
        
        return self
    
    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions from both models.
        
        Args:
            X: Feature matrix
        
        Returns:
            Dict with keys:
            - primary_pred: Primary model predictions (0/1)
            - primary_proba: Primary model probability
            - meta_pred: Meta model predictions (0/1)
            - meta_proba: Meta model probability
            - final_signal: Combined signal (1 if both predict 1, else 0)
        """
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        X_features = X[self.feature_cols]
        
        # Primary model predictions
        primary_pred = self.primary_model.predict(X_features)
        primary_proba = self.primary_model.predict_proba(X_features)[:, 1]
        
        # Augment features for meta model
        X_meta = X_features.copy()
        X_meta['primary_pred'] = primary_pred
        X_meta['primary_proba'] = primary_proba
        
        # Meta model predictions
        meta_pred = self.meta_model.predict(X_meta)
        meta_proba = self.meta_model.predict_proba(X_meta)[:, 1]
        
        # Final signal: Long if both primary AND meta predict positive
        final_signal = (primary_pred == 1) & (meta_pred == 1)
        
        return {
            'primary_pred': primary_pred,
            'primary_proba': primary_proba,
            'meta_pred': meta_pred,
            'meta_proba': meta_proba,
            'final_signal': final_signal.astype(int)
        }
    
    def get_feature_importance(self) -> Dict[str, pd.DataFrame]:
        """
        Get feature importance from both models.
        
        Returns:
            Dict with 'primary' and 'meta' DataFrames
        """
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted.")
        
        # Primary model importance
        primary_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.primary_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Meta model importance (includes primary_pred and primary_proba)
        meta_features = self.feature_cols + ['primary_pred', 'primary_proba']
        meta_importance = pd.DataFrame({
            'feature': meta_features,
            'importance': self.meta_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return {
            'primary': primary_importance,
            'meta': meta_importance
        }


def generate_walk_forward_splits(df: pd.DataFrame,
                                  config: WalkForwardConfig = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate walk-forward validation splits.
    
    Uses expanding window with embargo period between train and test.
    
    Args:
        df: DataFrame with DatetimeIndex or 'date' column
        config: Walk-forward configuration
    
    Returns:
        List of (train_idx, test_idx) tuples
    """
    if config is None:
        config = WalkForwardConfig()
    
    n = len(df)
    splits = []
    
    # Start after minimum training period
    current_test_start = config.min_train_days + config.embargo_days
    
    while current_test_start + config.test_window_days <= n:
        # Train: [0, current_test_start - embargo_days)
        train_end = current_test_start - config.embargo_days
        train_idx = np.arange(0, train_end)
        
        # Test: [current_test_start, current_test_start + test_window_days)
        test_end = min(current_test_start + config.test_window_days, n)
        test_idx = np.arange(current_test_start, test_end)
        
        splits.append((train_idx, test_idx))
        
        # Move to next test window
        current_test_start = test_end + config.embargo_days
    
    return splits


def run_walk_forward_experiment(df: pd.DataFrame,
                                 feature_cols: List[str],
                                 primary_target_col: str = 'primary_target',
                                 tbm_target_col: str = 'tbm_label',
                                 wf_config: WalkForwardConfig = None,
                                 model_config: ModelConfig = None,
                                 verbose: bool = True) -> pd.DataFrame:
    """
    Run walk-forward validation experiment.
    
    Args:
        df: DataFrame with features and targets
        feature_cols: List of feature column names
        primary_target_col: Column name for primary target
        tbm_target_col: Column name for TBM target
        wf_config: Walk-forward configuration
        model_config: Model configuration
        verbose: Print progress
    
    Returns:
        DataFrame with predictions for all test periods
    """
    if wf_config is None:
        wf_config = WalkForwardConfig()
    
    splits = generate_walk_forward_splits(df, wf_config)
    
    if verbose:
        print(f"Generated {len(splits)} walk-forward folds")
    
    all_results = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        if verbose:
            train_start_date = df.iloc[train_idx[0]]['date']
            train_end_date = df.iloc[train_idx[-1]]['date']
            test_start_date = df.iloc[test_idx[0]]['date']
            test_end_date = df.iloc[test_idx[-1]]['date']
            print(f"\nFold {fold_idx + 1}/{len(splits)}:")
            print(f"  Train: {train_start_date.date()} to {train_end_date.date()} ({len(train_idx)} days)")
            print(f"  Test:  {test_start_date.date()} to {test_end_date.date()} ({len(test_idx)} days)")
        
        # Get train and test data
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]
        
        # Fit pipeline on training data
        pipeline = MetaLabelingPipeline(
            primary_config=model_config,
            meta_config=model_config
        )
        
        try:
            pipeline.fit(
                X=train_df,
                primary_target=train_df[primary_target_col],
                tbm_target=train_df[tbm_target_col],
                feature_cols=feature_cols
            )
        except Exception as e:
            print(f"  Error fitting fold {fold_idx + 1}: {e}")
            continue
        
        # Predict on test data
        predictions = pipeline.predict(test_df)
        
        # Store results
        fold_results = test_df[['date', 'close', primary_target_col, tbm_target_col]].copy()
        fold_results['fold'] = fold_idx + 1
        fold_results['primary_pred'] = predictions['primary_pred']
        fold_results['primary_proba'] = predictions['primary_proba']
        fold_results['meta_pred'] = predictions['meta_pred']
        fold_results['meta_proba'] = predictions['meta_proba']
        fold_results['final_signal'] = predictions['final_signal']
        
        all_results.append(fold_results)
        
        if verbose:
            # Quick metrics for this fold
            valid_mask = ~fold_results[tbm_target_col].isna()
            if valid_mask.sum() > 0:
                meta_acc = (fold_results.loc[valid_mask, 'meta_pred'] == 
                           fold_results.loc[valid_mask, tbm_target_col]).mean()
                print(f"  Meta model accuracy: {meta_acc:.3f}")
    
    # Combine all folds
    results_df = pd.concat(all_results, ignore_index=True)
    
    if verbose:
        print(f"\nTotal test predictions: {len(results_df)}")
    
    return results_df


if __name__ == "__main__":
    # Test the models module
    import sys
    sys.path.insert(0, '.')
    from data_loader import create_master_dataset, load_festive_dates
    from feature_engineering import engineer_all_features, get_feature_columns
    from tbm_labels import generate_tbm_labels, generate_primary_target, TBMMode
    
    print("="*60)
    print("META-LABELING PIPELINE TEST")
    print("="*60)
    
    # Load and prepare data
    print("\n--- Loading Data ---")
    master_df = create_master_dataset(start_date="2018-01-01", end_date="2025-12-31")
    festive_df = load_festive_dates("general-info-data")
    
    # Feature engineering
    print("\n--- Feature Engineering ---")
    featured_df = engineer_all_features(master_df, festive_df, include_macro=True)
    
    # Generate targets
    print("\n--- Generating Targets ---")
    featured_df = generate_primary_target(featured_df)
    featured_df = generate_tbm_labels(featured_df, mode=TBMMode.POSITION)
    
    # Get feature columns
    feature_groups = get_feature_columns(include_macro=True)
    feature_cols = [col for group in feature_groups.values() for col in group]
    
    print(f"Total features: {len(feature_cols)}")
    
    # Run walk-forward experiment
    print("\n--- Running Walk-Forward Experiment ---")
    results = run_walk_forward_experiment(
        df=featured_df,
        feature_cols=feature_cols,
        wf_config=WalkForwardConfig(
            embargo_days=21,
            test_window_days=63,
            min_train_days=504
        ),
        verbose=True
    )
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Total predictions: {len(results)}")
    print(f"Unique folds: {results['fold'].nunique()}")
    print(f"\nFinal signal distribution:")
    print(results['final_signal'].value_counts())
