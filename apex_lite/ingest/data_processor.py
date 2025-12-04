"""Data processor for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import warnings

from ..utils import setup_logger, Config
from ..utils.data_utils import validate_data, clean_data, resample_data, align_data
from ..utils.math_utils import detect_outliers, winsorize


class DataProcessor:
    """Process and prepare market data for feature engineering"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(__name__)
        self.processed_data_dir = Path(config.data.data_path) / "processed"
    
    def process_single_symbol(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Process data for a single symbol
        
        Args:
            df: Raw OHLCV DataFrame
            symbol: Trading symbol
        
        Returns:
            Processed DataFrame
        """
        self.logger.info(f"Processing {symbol} data: {len(df)} records")
        
        # Make a copy to avoid modifying original
        processed_df = df.copy()
        
        # 1. Basic validation and cleaning
        validation_result = validate_data(processed_df)
        if not validation_result['is_valid']:
            self.logger.warning(f"Data quality issues for {symbol}: {validation_result['issues']}")
        
        processed_df = clean_data(processed_df)
        
        # 2. Handle missing values with forward fill (limited)
        processed_df = self._handle_missing_values(processed_df, symbol)
        
        # 3. Detect and handle outliers
        processed_df = self._handle_outliers(processed_df, symbol)
        
        # 4. Add basic derived columns
        processed_df = self._add_basic_features(processed_df)
        
        # 5. Resample if needed
        target_timeframe = self.config.data.timeframe
        if target_timeframe != '1m':
            processed_df = self._resample_data(processed_df, target_timeframe)
        
        # 6. Final validation
        processed_df = self._final_validation(processed_df, symbol)
        
        self.logger.info(f"Processed {symbol}: {len(processed_df)} records after processing")
        return processed_df
    
    def _handle_missing_values(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Handle missing values in OHLCV data
        
        Args:
            df: DataFrame with potential missing values
            symbol: Trading symbol for logging
        
        Returns:
            DataFrame with missing values handled
        """
        initial_count = len(df)
        missing_counts = df.isnull().sum()
        
        if missing_counts.sum() > 0:
            self.logger.warning(f"{symbol} missing values: {missing_counts.to_dict()}")
            
            # Forward fill with limit (max 3 periods)
            df_filled = df.fillna(method='ffill', limit=3)
            
            # For remaining NaNs, use interpolation for price columns
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in df_filled.columns:
                    df_filled[col] = df_filled[col].interpolate(method='linear', limit=5)
            
            # For volume, use forward fill or zero
            if 'volume' in df_filled.columns:
                df_filled['volume'] = df_filled['volume'].fillna(0)
            
            # Drop rows that still have NaN in critical columns
            critical_cols = ['open', 'high', 'low', 'close']
            before_drop = len(df_filled)
            df_filled = df_filled.dropna(subset=critical_cols)
            after_drop = len(df_filled)
            
            if before_drop > after_drop:
                self.logger.warning(f"{symbol}: Dropped {before_drop - after_drop} rows with missing critical data")
            
            return df_filled
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Detect and handle outliers in price data
        
        Args:
            df: DataFrame with potential outliers
            symbol: Trading symbol for logging
        
        Returns:
            DataFrame with outliers handled
        """
        df_clean = df.copy()
        
        # Check for obvious data errors
        price_cols = ['open', 'high', 'low', 'close']
        
        # 1. Check for negative or zero prices
        for col in price_cols:
            if col in df_clean.columns:
                invalid_prices = (df_clean[col] <= 0)
                if invalid_prices.sum() > 0:
                    self.logger.warning(f"{symbol}: Found {invalid_prices.sum()} invalid {col} prices")
                    # Replace with previous valid price
                    df_clean.loc[invalid_prices, col] = np.nan
                    df_clean[col] = df_clean[col].fillna(method='ffill')
        
        # 2. Check for OHLC consistency
        if all(col in df_clean.columns for col in price_cols):
            # High should be >= max(open, close)
            # Low should be <= min(open, close)
            high_issues = df_clean['high'] < np.maximum(df_clean['open'], df_clean['close'])
            low_issues = df_clean['low'] > np.minimum(df_clean['open'], df_clean['close'])
            
            if high_issues.sum() > 0:
                self.logger.warning(f"{symbol}: Found {high_issues.sum()} high price inconsistencies")
                df_clean.loc[high_issues, 'high'] = np.maximum(
                    df_clean.loc[high_issues, 'open'], 
                    df_clean.loc[high_issues, 'close']
                )
            
            if low_issues.sum() > 0:
                self.logger.warning(f"{symbol}: Found {low_issues.sum()} low price inconsistencies")
                df_clean.loc[low_issues, 'low'] = np.minimum(
                    df_clean.loc[low_issues, 'open'], 
                    df_clean.loc[low_issues, 'close']
                )
        
        # 3. Detect extreme price movements (potential data errors)
        if 'close' in df_clean.columns:
            returns = df_clean['close'].pct_change()
            
            # Flag returns > 50% or < -50% as potential errors
            extreme_returns = (returns.abs() > 0.5)
            
            if extreme_returns.sum() > 0:
                self.logger.warning(f"{symbol}: Found {extreme_returns.sum()} extreme returns (>50%)")
                
                # For crypto, this might be normal, so just log
                # For traditional assets, you might want to cap or remove
                
        # 4. Handle volume outliers
        if 'volume' in df_clean.columns:
            volume_outliers = detect_outliers(df_clean['volume'], method='iqr', threshold=3.0)
            
            if volume_outliers.sum() > 0:
                self.logger.info(f"{symbol}: Found {volume_outliers.sum()} volume outliers")
                # Winsorize volume outliers instead of removing
                df_clean['volume'] = winsorize(df_clean['volume'], limits=(0.001, 0.999))
        
        return df_clean
    
    def _add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic derived features
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with additional basic features
        """
        df_enhanced = df.copy()
        
        # Price-based features
        if all(col in df_enhanced.columns for col in ['high', 'low', 'close']):
            # Typical price
            df_enhanced['typical_price'] = (df_enhanced['high'] + df_enhanced['low'] + df_enhanced['close']) / 3
            
            # Price range
            df_enhanced['price_range'] = df_enhanced['high'] - df_enhanced['low']
            df_enhanced['price_range_pct'] = df_enhanced['price_range'] / df_enhanced['close']
        
        if all(col in df_enhanced.columns for col in ['open', 'close']):
            # Body size (open to close)
            df_enhanced['body_size'] = df_enhanced['close'] - df_enhanced['open']
            df_enhanced['body_size_pct'] = df_enhanced['body_size'] / df_enhanced['open']
        
        # Volume-based features
        if 'volume' in df_enhanced.columns:
            # Volume moving averages
            df_enhanced['volume_ma_20'] = df_enhanced['volume'].rolling(20).mean()
            df_enhanced['volume_ratio'] = df_enhanced['volume'] / df_enhanced['volume_ma_20']
            
            # Volume-price features
            if 'typical_price' in df_enhanced.columns:
                df_enhanced['vwap_simple'] = (
                    (df_enhanced['typical_price'] * df_enhanced['volume']).rolling(20).sum() /
                    df_enhanced['volume'].rolling(20).sum()
                )
        
        # Time-based features
        df_enhanced['hour'] = df_enhanced.index.hour
        df_enhanced['day_of_week'] = df_enhanced.index.dayofweek
        df_enhanced['is_weekend'] = df_enhanced['day_of_week'].isin([5, 6]).astype(int)
        
        return df_enhanced
    
    def _resample_data(self, df: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
        """Resample data to target timeframe
        
        Args:
            df: DataFrame with minute data
            target_timeframe: Target timeframe (5m, 15m, 1h, etc.)
        
        Returns:
            Resampled DataFrame
        """
        try:
            resampled_df = resample_data(df, target_timeframe)
            self.logger.info(f"Resampled from {len(df)} to {len(resampled_df)} records ({target_timeframe})")
            return resampled_df
        
        except Exception as e:
            self.logger.error(f"Failed to resample data: {e}")
            return df
    
    def _final_validation(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Final validation and cleanup
        
        Args:
            df: Processed DataFrame
            symbol: Trading symbol
        
        Returns:
            Final validated DataFrame
        """
        # Remove any remaining infinite values
        df_clean = df.replace([np.inf, -np.inf], np.nan)
        
        # Drop rows with NaN in critical columns
        critical_cols = ['open', 'high', 'low', 'close']
        available_critical = [col for col in critical_cols if col in df_clean.columns]
        
        before_drop = len(df_clean)
        df_clean = df_clean.dropna(subset=available_critical)
        after_drop = len(df_clean)
        
        if before_drop > after_drop:
            self.logger.info(f"{symbol}: Final cleanup removed {before_drop - after_drop} rows")
        
        # Ensure data is sorted by timestamp
        df_clean = df_clean.sort_index()
        
        # Remove duplicate timestamps
        if df_clean.index.duplicated().sum() > 0:
            self.logger.warning(f"{symbol}: Removing {df_clean.index.duplicated().sum()} duplicate timestamps")
            df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
        
        return df_clean
    
    def process_multiple_symbols(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Process data for multiple symbols
        
        Args:
            data_dict: Dictionary mapping symbol to raw DataFrame
        
        Returns:
            Dictionary mapping symbol to processed DataFrame
        """
        processed_data = {}
        
        for symbol, df in data_dict.items():
            try:
                processed_df = self.process_single_symbol(df, symbol)
                if not processed_df.empty:
                    processed_data[symbol] = processed_df
                else:
                    self.logger.warning(f"No data remaining after processing {symbol}")
            
            except Exception as e:
                self.logger.error(f"Failed to process {symbol}: {e}")
        
        return processed_data
    
    def align_multiple_symbols(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Align timestamps across multiple symbols
        
        Args:
            data_dict: Dictionary mapping symbol to DataFrame
        
        Returns:
            Dictionary with aligned DataFrames
        """
        if len(data_dict) <= 1:
            return data_dict
        
        try:
            # Get list of DataFrames
            dfs = list(data_dict.values())
            symbols = list(data_dict.keys())
            
            # Align timestamps
            aligned_dfs = align_data(dfs)
            
            # Create result dictionary
            aligned_data = {}
            for symbol, aligned_df in zip(symbols, aligned_dfs):
                aligned_data[symbol] = aligned_df
                self.logger.info(f"Aligned {symbol}: {len(aligned_df)} records")
            
            return aligned_data
        
        except Exception as e:
            self.logger.error(f"Failed to align symbols: {e}")
            return data_dict
    
    def get_data_summary(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
        """Get summary statistics for processed data
        
        Args:
            data_dict: Dictionary mapping symbol to DataFrame
        
        Returns:
            Dictionary with summary statistics
        """
        summaries = {}
        
        for symbol, df in data_dict.items():
            try:
                summary = {
                    'records': len(df),
                    'start_date': df.index.min().strftime('%Y-%m-%d %H:%M:%S'),
                    'end_date': df.index.max().strftime('%Y-%m-%d %H:%M:%S'),
                    'columns': list(df.columns),
                    'missing_values': df.isnull().sum().to_dict(),
                    'data_types': df.dtypes.astype(str).to_dict()
                }
                
                # Add price statistics if available
                if 'close' in df.columns:
                    summary['price_stats'] = {
                        'min': float(df['close'].min()),
                        'max': float(df['close'].max()),
                        'mean': float(df['close'].mean()),
                        'std': float(df['close'].std())
                    }
                
                # Add volume statistics if available
                if 'volume' in df.columns:
                    summary['volume_stats'] = {
                        'min': float(df['volume'].min()),
                        'max': float(df['volume'].max()),
                        'mean': float(df['volume'].mean()),
                        'std': float(df['volume'].std())
                    }
                
                summaries[symbol] = summary
            
            except Exception as e:
                self.logger.error(f"Failed to generate summary for {symbol}: {e}")
                summaries[symbol] = {'error': str(e)}
        
        return summaries
    
    def save_processed_data(self, data_dict: Dict[str, pd.DataFrame]) -> bool:
        """Save processed data to parquet files
        
        Args:
            data_dict: Dictionary mapping symbol to DataFrame
        
        Returns:
            True if all saves successful
        """
        success_count = 0
        
        for symbol, df in data_dict.items():
            try:
                output_path = self.processed_data_dir / f"{symbol}_processed.parquet"
                df.to_parquet(output_path, compression='snappy')
                
                self.logger.info(f"Saved processed data for {symbol}: {len(df)} records")
                success_count += 1
            
            except Exception as e:
                self.logger.error(f"Failed to save processed data for {symbol}: {e}")
        
        return success_count == len(data_dict)
    
    def load_processed_data(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        """Load processed data from parquet files
        
        Args:
            symbols: List of symbols to load
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        data_dict = {}
        
        for symbol in symbols:
            try:
                parquet_path = self.processed_data_dir / f"{symbol}_processed.parquet"
                
                if parquet_path.exists():
                    df = pd.read_parquet(parquet_path)
                    data_dict[symbol] = df
                    self.logger.info(f"Loaded processed data for {symbol}: {len(df)} records")
                else:
                    self.logger.warning(f"No processed data found for {symbol}")
            
            except Exception as e:
                self.logger.error(f"Failed to load processed data for {symbol}: {e}")
        
        return data_dict