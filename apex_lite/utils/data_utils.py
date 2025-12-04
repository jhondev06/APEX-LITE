"""Data utilities for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from pathlib import Path
import warnings


def validate_data(df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    """Validate OHLCV data quality
    
    Args:
        df: DataFrame with OHLCV data
        symbol: Symbol name for reporting
    
    Returns:
        Dictionary with validation results
    """
    results = {
        'symbol': symbol,
        'total_rows': len(df),
        'date_range': (df.index.min(), df.index.max()) if len(df) > 0 else (None, None),
        'missing_data_pct': 0.0,
        'duplicate_rows': 0,
        'negative_values': 0,
        'zero_volume_pct': 0.0,
        'price_gaps': 0,
        'errors': [],
        'warnings': []
    }
    
    if len(df) == 0:
        results['errors'].append("DataFrame is empty")
        return results
    
    # Check for missing data
    missing_count = df.isnull().sum().sum()
    results['missing_data_pct'] = (missing_count / (len(df) * len(df.columns))) * 100
    
    if results['missing_data_pct'] > 0.1:
        results['errors'].append(f"Missing data: {results['missing_data_pct']:.2f}% (threshold: 0.1%)")
    
    # Check for duplicates
    results['duplicate_rows'] = df.index.duplicated().sum()
    if results['duplicate_rows'] > 0:
        results['errors'].append(f"Found {results['duplicate_rows']} duplicate timestamps")
    
    # Check for negative values in OHLCV
    ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
    available_cols = [col for col in ohlcv_cols if col in df.columns]
    
    for col in available_cols:
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            results['negative_values'] += negative_count
            results['errors'].append(f"Found {negative_count} negative values in {col}")
    
    # Check volume
    if 'volume' in df.columns:
        zero_volume_count = (df['volume'] == 0).sum()
        results['zero_volume_pct'] = (zero_volume_count / len(df)) * 100
        
        if results['zero_volume_pct'] > 5.0:
            results['warnings'].append(f"High zero volume: {results['zero_volume_pct']:.1f}%")
    
    # Check for price gaps (>10% change)
    if 'close' in df.columns and len(df) > 1:
        price_changes = df['close'].pct_change().abs()
        large_gaps = (price_changes > 0.10).sum()
        results['price_gaps'] = large_gaps
        
        if large_gaps > len(df) * 0.001:  # More than 0.1% of data
            results['warnings'].append(f"Found {large_gaps} large price gaps (>10%)")
    
    # Check OHLC consistency
    if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
        # High should be >= max(open, close)
        high_errors = (df['high'] < df[['open', 'close']].max(axis=1)).sum()
        # Low should be <= min(open, close)
        low_errors = (df['low'] > df[['open', 'close']].min(axis=1)).sum()
        
        if high_errors > 0:
            results['errors'].append(f"Found {high_errors} rows where high < max(open, close)")
        if low_errors > 0:
            results['errors'].append(f"Found {low_errors} rows where low > min(open, close)")
    
    return results


def clean_data(df: pd.DataFrame, 
               remove_duplicates: bool = True,
               fill_missing: bool = True,
               remove_outliers: bool = True,
               outlier_std: float = 5.0) -> pd.DataFrame:
    """Clean OHLCV data
    
    Args:
        df: DataFrame with OHLCV data
        remove_duplicates: Remove duplicate timestamps
        fill_missing: Fill missing values
        remove_outliers: Remove extreme outliers
        outlier_std: Standard deviations for outlier detection
    
    Returns:
        Cleaned DataFrame
    """
    df_clean = df.copy()
    
    # Remove duplicates
    if remove_duplicates:
        initial_len = len(df_clean)
        df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
        removed = initial_len - len(df_clean)
        if removed > 0:
            warnings.warn(f"Removed {removed} duplicate timestamps")
    
    # Fill missing values
    if fill_missing:
        # Forward fill first, then backward fill
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
    
    # Remove outliers
    if remove_outliers and 'close' in df_clean.columns:
        # Calculate returns for outlier detection
        returns = df_clean['close'].pct_change()
        mean_return = returns.mean()
        std_return = returns.std()
        
        # Identify outliers
        outlier_threshold = outlier_std * std_return
        outliers = (returns - mean_return).abs() > outlier_threshold
        
        if outliers.sum() > 0:
            warnings.warn(f"Found {outliers.sum()} outliers (>{outlier_std} std)")
            # Instead of removing, cap the outliers
            upper_bound = mean_return + outlier_threshold
            lower_bound = mean_return - outlier_threshold
            
            # Cap returns and recalculate prices
            capped_returns = returns.clip(lower_bound, upper_bound)
            df_clean['close'] = df_clean['close'].iloc[0] * (1 + capped_returns).cumprod()
    
    return df_clean


def resample_data(df: pd.DataFrame, 
                  target_freq: str = '1T',
                  method: str = 'ohlc') -> pd.DataFrame:
    """Resample OHLCV data to different frequency
    
    Args:
        df: DataFrame with OHLCV data
        target_freq: Target frequency (e.g., '1T' for 1 minute, '5T' for 5 minutes)
        method: Resampling method ('ohlc' or 'last')
    
    Returns:
        Resampled DataFrame
    """
    if method == 'ohlc':
        # Standard OHLCV resampling
        resampled = df.resample(target_freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        # Add additional columns if present
        if 'n_trades' in df.columns:
            resampled['n_trades'] = df['n_trades'].resample(target_freq).sum()
        if 'quote_volume' in df.columns:
            resampled['quote_volume'] = df['quote_volume'].resample(target_freq).sum()
    
    else:
        # Simple last value resampling
        resampled = df.resample(target_freq).last()
    
    # Remove rows with NaN values
    resampled = resampled.dropna()
    
    return resampled


def align_data(dfs: List[pd.DataFrame], 
               method: str = 'inner') -> List[pd.DataFrame]:
    """Align multiple DataFrames by timestamp
    
    Args:
        dfs: List of DataFrames to align
        method: Alignment method ('inner', 'outer', 'left', 'right')
    
    Returns:
        List of aligned DataFrames
    """
    if len(dfs) <= 1:
        return dfs
    
    # Get common index
    if method == 'inner':
        common_index = dfs[0].index
        for df in dfs[1:]:
            common_index = common_index.intersection(df.index)
    elif method == 'outer':
        common_index = dfs[0].index
        for df in dfs[1:]:
            common_index = common_index.union(df.index)
    else:
        raise ValueError(f"Unsupported alignment method: {method}")
    
    # Align all DataFrames
    aligned_dfs = []
    for df in dfs:
        aligned_df = df.reindex(common_index)
        if method == 'outer':
            # Forward fill missing values for outer join
            aligned_df = aligned_df.fillna(method='ffill')
        aligned_dfs.append(aligned_df)
    
    return aligned_dfs


def split_data_by_date(df: pd.DataFrame, 
                       split_dates: List[str]) -> List[pd.DataFrame]:
    """Split DataFrame by date ranges
    
    Args:
        df: DataFrame with datetime index
        split_dates: List of date strings (YYYY-MM-DD)
    
    Returns:
        List of DataFrames split by dates
    """
    splits = []
    
    for i in range(len(split_dates) - 1):
        start_date = pd.to_datetime(split_dates[i])
        end_date = pd.to_datetime(split_dates[i + 1])
        
        mask = (df.index >= start_date) & (df.index < end_date)
        split_df = df[mask].copy()
        
        if len(split_df) > 0:
            splits.append(split_df)
    
    return splits


def calculate_data_quality_score(validation_results: Dict[str, Any]) -> float:
    """Calculate overall data quality score (0-100)
    
    Args:
        validation_results: Results from validate_data()
    
    Returns:
        Quality score between 0 and 100
    """
    score = 100.0
    
    # Penalize missing data
    if validation_results['missing_data_pct'] > 0:
        score -= min(validation_results['missing_data_pct'] * 10, 30)
    
    # Penalize duplicates
    if validation_results['duplicate_rows'] > 0:
        duplicate_pct = (validation_results['duplicate_rows'] / validation_results['total_rows']) * 100
        score -= min(duplicate_pct * 5, 20)
    
    # Penalize negative values
    if validation_results['negative_values'] > 0:
        score -= 20
    
    # Penalize high zero volume
    if validation_results['zero_volume_pct'] > 5:
        score -= min((validation_results['zero_volume_pct'] - 5) * 2, 15)
    
    # Penalize price gaps
    if validation_results['price_gaps'] > 0:
        gap_pct = (validation_results['price_gaps'] / validation_results['total_rows']) * 100
        score -= min(gap_pct * 100, 15)
    
    return max(score, 0.0)


def save_data_report(validation_results: Dict[str, Any], 
                     output_path: Path) -> None:
    """Save data validation report
    
    Args:
        validation_results: Results from validate_data()
        output_path: Path to save report
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    quality_score = calculate_data_quality_score(validation_results)
    
    report = f"""# Data Quality Report - {validation_results['symbol']}

## Summary
- **Quality Score**: {quality_score:.1f}/100
- **Total Rows**: {validation_results['total_rows']:,}
- **Date Range**: {validation_results['date_range'][0]} to {validation_results['date_range'][1]}

## Data Quality Metrics
- **Missing Data**: {validation_results['missing_data_pct']:.3f}%
- **Duplicate Rows**: {validation_results['duplicate_rows']}
- **Negative Values**: {validation_results['negative_values']}
- **Zero Volume**: {validation_results['zero_volume_pct']:.1f}%
- **Price Gaps**: {validation_results['price_gaps']}

## Issues Found

### Errors
{chr(10).join(f'- {error}' for error in validation_results['errors']) if validation_results['errors'] else '- None'}

### Warnings
{chr(10).join(f'- {warning}' for warning in validation_results['warnings']) if validation_results['warnings'] else '- None'}

---
*Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)