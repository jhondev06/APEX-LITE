"""Feature pipeline for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler

from ..utils import setup_logger, Config
from .technical_features import TechnicalFeatures
from .labeling import TripleBarrierLabeling


class FeaturePipeline:
    """Complete feature engineering pipeline"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(__name__)
        
        # Initialize components
        self.technical_features = TechnicalFeatures(config)
        self.labeling = TripleBarrierLabeling(config)
        
        # Pipeline state
        self.feature_columns = None
        self.scaler = None
        self.is_fitted = False
        
        # Paths
        self.artifacts_dir = Path(config.get_artifacts_path())
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    def fit(self, ohlcv_data: pd.DataFrame, 
           save_artifacts: bool = True) -> 'FeaturePipeline':
        """Fit the feature pipeline
        
        Args:
            ohlcv_data: OHLCV DataFrame for fitting
            save_artifacts: Whether to save fitted artifacts
        
        Returns:
            Self for method chaining
        """
        self.logger.info(f"Fitting feature pipeline on {len(ohlcv_data)} records")
        
        # Generate features
        features = self.technical_features.generate_all_features(ohlcv_data)
        
        # Clean features
        features_clean = self.technical_features.clean_features(features)
        
        # Store feature columns
        self.feature_columns = features_clean.columns.tolist()
        
        # Fit scaler on numeric features
        numeric_features = features_clean.select_dtypes(include=[np.number])
        
        if len(numeric_features.columns) > 0:
            # Use RobustScaler for better handling of outliers
            self.scaler = RobustScaler()
            self.scaler.fit(numeric_features.fillna(0))
        
        self.is_fitted = True
        
        # Save artifacts
        if save_artifacts:
            self.save_artifacts()
        
        self.logger.info(f"Pipeline fitted with {len(self.feature_columns)} features")
        
        return self
    
    def transform(self, ohlcv_data: pd.DataFrame, 
                 scale_features: bool = True) -> pd.DataFrame:
        """Transform OHLCV data to features
        
        Args:
            ohlcv_data: OHLCV DataFrame
            scale_features: Whether to scale numeric features
        
        Returns:
            Features DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")
        
        # Generate features
        features = self.technical_features.generate_all_features(ohlcv_data)
        
        # Clean features
        features_clean = self.technical_features.clean_features(features)
        
        # Ensure same columns as training
        missing_cols = set(self.feature_columns) - set(features_clean.columns)
        extra_cols = set(features_clean.columns) - set(self.feature_columns)
        
        if missing_cols:
            self.logger.warning(f"Missing features: {missing_cols}")
            # Add missing columns with zeros
            for col in missing_cols:
                features_clean[col] = 0
        
        if extra_cols:
            self.logger.warning(f"Extra features: {extra_cols}")
            # Remove extra columns
            features_clean = features_clean.drop(columns=list(extra_cols))
        
        # Reorder columns to match training
        features_clean = features_clean[self.feature_columns]
        
        # Scale features if requested
        if scale_features and self.scaler is not None:
            numeric_cols = features_clean.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 0:
                features_scaled = features_clean.copy()
                features_scaled[numeric_cols] = self.scaler.transform(
                    features_clean[numeric_cols].fillna(0)
                )
                return features_scaled
        
        return features_clean
    
    def fit_transform(self, ohlcv_data: pd.DataFrame, 
                     scale_features: bool = True,
                     save_artifacts: bool = True) -> pd.DataFrame:
        """Fit pipeline and transform data
        
        Args:
            ohlcv_data: OHLCV DataFrame
            scale_features: Whether to scale features
            save_artifacts: Whether to save artifacts
        
        Returns:
            Features DataFrame
        """
        return self.fit(ohlcv_data, save_artifacts).transform(ohlcv_data, scale_features)
    
    def create_training_dataset(self, ohlcv_data: pd.DataFrame,
                              generate_labels: bool = True,
                              feature_selection: bool = True,
                              max_features: int = 30) -> Dict[str, Any]:
        """Create complete training dataset with features and labels
        
        Args:
            ohlcv_data: OHLCV DataFrame
            generate_labels: Whether to generate labels
            feature_selection: Whether to perform feature selection
            max_features: Maximum number of features to select
        
        Returns:
            Dictionary with features, labels, and metadata
        """
        self.logger.info("Creating training dataset")
        
        # Generate features
        if not self.is_fitted:
            features = self.fit_transform(ohlcv_data, scale_features=False)
        else:
            features = self.transform(ohlcv_data, scale_features=False)
        
        result = {
            'features': features,
            'feature_names': features.columns.tolist(),
            'n_samples': len(features)
        }
        
        # Generate labels if requested
        if generate_labels:
            self.logger.info("Generating triple barrier labels")
            labels_df = self.labeling.generate_labels(ohlcv_data)
            
            if not labels_df.empty:
                # Align features with labels
                aligned_features = features.reindex(labels_df.index).fillna(method='ffill')
                
                # Feature selection based on labels
                if feature_selection and len(aligned_features.columns) > max_features:
                    selected_features = self.technical_features.select_features(
                        aligned_features, 
                        labels_df['signed_return'],
                        method='correlation',
                        max_features=max_features
                    )
                    aligned_features = aligned_features[selected_features]
                    self.feature_columns = selected_features
                
                # Scale features
                if self.scaler is None:
                    numeric_cols = aligned_features.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        self.scaler = RobustScaler()
                        self.scaler.fit(aligned_features[numeric_cols].fillna(0))
                
                scaled_features = aligned_features.copy()
                numeric_cols = scaled_features.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0 and self.scaler is not None:
                    scaled_features[numeric_cols] = self.scaler.transform(
                        scaled_features[numeric_cols].fillna(0)
                    )
                
                # Create sample weights
                sample_weights = self.labeling.create_sample_weights(labels_df, method='time_decay')
                
                # Split data
                train_labels, val_labels, test_labels = self.labeling.split_labels_by_time(
                    labels_df, train_ratio=0.7, val_ratio=0.15
                )
                
                result.update({
                    'features': scaled_features,
                    'labels': labels_df,
                    'sample_weights': sample_weights,
                    'train_labels': train_labels,
                    'val_labels': val_labels,
                    'test_labels': test_labels,
                    'feature_names': scaled_features.columns.tolist(),
                    'n_labels': len(labels_df)
                })
                
                self.logger.info(f"Dataset created: {len(scaled_features)} features, {len(labels_df)} labels")
            else:
                self.logger.warning("No labels generated")
                result['labels'] = pd.DataFrame()
        
        return result
    
    def create_prediction_features(self, ohlcv_data: pd.DataFrame,
                                 lookback_periods: int = 100) -> pd.DataFrame:
        """Create features for live prediction
        
        Args:
            ohlcv_data: Recent OHLCV data
            lookback_periods: Number of periods to use for feature calculation
        
        Returns:
            Features for the latest timestamp
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before creating prediction features")
        
        # Use only recent data for efficiency
        recent_data = ohlcv_data.tail(lookback_periods + 50)  # Extra buffer for indicators
        
        # Generate features
        features = self.transform(recent_data, scale_features=True)
        
        # Return only the latest features
        latest_features = features.tail(1)
        
        return latest_features
    
    def validate_features(self, features: pd.DataFrame) -> Dict[str, Any]:
        """Validate feature quality
        
        Args:
            features: Features DataFrame
        
        Returns:
            Validation report
        """
        report = {
            'n_features': len(features.columns),
            'n_samples': len(features),
            'missing_values': features.isna().sum().to_dict(),
            'infinite_values': {},
            'constant_features': [],
            'high_correlation_pairs': []
        }
        
        # Check for infinite values
        for col in features.select_dtypes(include=[np.number]).columns:
            inf_count = np.isinf(features[col]).sum()
            if inf_count > 0:
                report['infinite_values'][col] = inf_count
        
        # Check for constant features
        for col in features.columns:
            if features[col].nunique() <= 1:
                report['constant_features'].append(col)
        
        # Check for high correlations
        numeric_features = features.select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 1:
            corr_matrix = numeric_features.corr().abs()
            
            # Find pairs with correlation > 0.95
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if corr_matrix.iloc[i, j] > 0.95:
                        high_corr_pairs.append((
                            corr_matrix.columns[i],
                            corr_matrix.columns[j],
                            corr_matrix.iloc[i, j]
                        ))
            
            report['high_correlation_pairs'] = high_corr_pairs
        
        # Overall quality score
        quality_issues = (
            len(report['infinite_values']) +
            len(report['constant_features']) +
            len(report['high_correlation_pairs'])
        )
        
        missing_pct = features.isna().mean().mean()
        
        if quality_issues == 0 and missing_pct < 0.05:
            report['quality'] = 'excellent'
        elif quality_issues <= 2 and missing_pct < 0.1:
            report['quality'] = 'good'
        elif quality_issues <= 5 and missing_pct < 0.2:
            report['quality'] = 'fair'
        else:
            report['quality'] = 'poor'
        
        return report
    
    def save_artifacts(self) -> bool:
        """Save pipeline artifacts
        
        Returns:
            True if successful
        """
        try:
            artifacts = {
                'feature_columns': self.feature_columns,
                'scaler': self.scaler,
                'is_fitted': self.is_fitted,
                'config': {
                    'lookback_periods': self.config.features.lookback_periods,
                    'return_periods': self.config.features.return_periods,
                    'winsorize_limits': self.config.features.winsorize_limits
                }
            }
            
            # Save to pickle file
            artifacts_path = self.artifacts_dir / 'feature_pipeline.pkl'
            joblib.dump(artifacts, artifacts_path)
            
            self.logger.info(f"Pipeline artifacts saved to {artifacts_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save artifacts: {e}")
            return False
    
    def load_artifacts(self) -> bool:
        """Load pipeline artifacts
        
        Returns:
            True if successful
        """
        try:
            artifacts_path = self.artifacts_dir / 'feature_pipeline.pkl'
            
            if not artifacts_path.exists():
                self.logger.warning(f"No artifacts found at {artifacts_path}")
                return False
            
            artifacts = joblib.load(artifacts_path)
            
            self.feature_columns = artifacts['feature_columns']
            self.scaler = artifacts['scaler']
            self.is_fitted = artifacts['is_fitted']
            
            self.logger.info(f"Pipeline artifacts loaded from {artifacts_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load artifacts: {e}")
            return False
    
    def get_feature_importance(self, model, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
        """Get feature importance from trained model
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: Optional feature names (uses pipeline features if None)
        
        Returns:
            DataFrame with feature importance
        """
        if feature_names is None:
            feature_names = self.feature_columns
        
        if not hasattr(model, 'feature_importances_'):
            raise ValueError("Model does not have feature_importances_ attribute")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def analyze_feature_stability(self, ohlcv_data_list: List[pd.DataFrame]) -> pd.DataFrame:
        """Analyze feature stability across different time periods
        
        Args:
            ohlcv_data_list: List of OHLCV DataFrames from different periods
        
        Returns:
            DataFrame with stability metrics
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before analyzing stability")
        
        feature_stats = []
        
        for i, ohlcv_data in enumerate(ohlcv_data_list):
            features = self.transform(ohlcv_data, scale_features=False)
            
            # Calculate statistics for each feature
            stats = features.describe().T
            stats['period'] = i
            feature_stats.append(stats)
        
        # Combine all periods
        all_stats = pd.concat(feature_stats, ignore_index=True)
        
        # Calculate stability metrics
        stability_metrics = []
        
        for feature in self.feature_columns:
            feature_data = all_stats[all_stats.index.get_level_values(0) == feature]
            
            if len(feature_data) > 1:
                # Coefficient of variation for mean and std
                mean_cv = feature_data['mean'].std() / (feature_data['mean'].mean() + 1e-8)
                std_cv = feature_data['std'].std() / (feature_data['std'].mean() + 1e-8)
                
                stability_metrics.append({
                    'feature': feature,
                    'mean_stability': 1 / (1 + mean_cv),  # Higher is more stable
                    'std_stability': 1 / (1 + std_cv),
                    'overall_stability': 1 / (1 + (mean_cv + std_cv) / 2)
                })
        
        stability_df = pd.DataFrame(stability_metrics)
        stability_df = stability_df.sort_values('overall_stability', ascending=False)
        
        return stability_df
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get summary of pipeline configuration and state
        
        Returns:
            Dictionary with pipeline summary
        """
        summary = {
            'is_fitted': self.is_fitted,
            'n_features': len(self.feature_columns) if self.feature_columns else 0,
            'feature_columns': self.feature_columns,
            'scaler_type': type(self.scaler).__name__ if self.scaler else None,
            'config': {
                'lookback_periods': self.config.features.lookback_periods,
                'return_periods': self.config.features.return_periods,
                'winsorize_limits': self.config.features.winsorize_limits,
                'labeling_horizon': self.config.labeling.horizon,
                'profit_multiplier': self.config.labeling.profit_multiplier,
                'stop_multiplier': self.config.labeling.stop_multiplier
            }
        }
        
        return summary