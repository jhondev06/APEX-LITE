"""Triple Barrier Labeling for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from ..utils import setup_logger, Config
from ..utils.math_utils import calculate_atr


class TripleBarrierLabeling:
    """Triple Barrier Method for generating labels without look-ahead bias"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(__name__)
        
        # Labeling parameters
        self.horizon = config.labeling.horizon
        self.profit_multiplier = config.labeling.profit_multiplier
        self.stop_multiplier = config.labeling.stop_multiplier
        self.embargo_periods = config.labeling.embargo_periods
        
    def calculate_barriers(self, prices: pd.Series, 
                          volatility: pd.Series,
                          horizon: Optional[int] = None) -> pd.DataFrame:
        """Calculate triple barriers for each timestamp
        
        Args:
            prices: Price series (typically close prices)
            volatility: Volatility measure (ATR or rolling std)
            horizon: Time horizon in periods (overrides config)
        
        Returns:
            DataFrame with barrier levels
        """
        if horizon is None:
            horizon = self.horizon
        
        barriers = pd.DataFrame(index=prices.index)
        
        # Current price (entry price)
        barriers['entry_price'] = prices
        
        # Profit barrier (upper)
        barriers['profit_barrier'] = prices + (volatility * self.profit_multiplier)
        
        # Stop barrier (lower)
        barriers['stop_barrier'] = prices - (volatility * self.stop_multiplier)
        
        # Time barrier (vertical)
        barriers['time_barrier'] = barriers.index + pd.Timedelta(minutes=horizon)
        
        return barriers
    
    def apply_triple_barrier(self, prices: pd.Series, 
                           barriers: pd.DataFrame,
                           side: Optional[pd.Series] = None) -> pd.DataFrame:
        """Apply triple barrier method to generate labels
        
        Args:
            prices: Price series
            barriers: Barrier levels from calculate_barriers
            side: Optional side prediction (1 for long, -1 for short, 0 for neutral)
        
        Returns:
            DataFrame with labels and metadata
        """
        results = []
        
        for idx, (timestamp, barrier_row) in enumerate(barriers.iterrows()):
            try:
                # Get future prices within the time horizon
                future_prices = prices.loc[timestamp:barrier_row['time_barrier']]
                
                if len(future_prices) <= 1:
                    continue
                
                # Skip the first price (entry price)
                future_prices = future_prices.iloc[1:]
                
                if len(future_prices) == 0:
                    continue
                
                entry_price = barrier_row['entry_price']
                profit_barrier = barrier_row['profit_barrier']
                stop_barrier = barrier_row['stop_barrier']
                
                # Find first touch of any barrier
                profit_touches = future_prices >= profit_barrier
                stop_touches = future_prices <= stop_barrier
                
                # Get first touch timestamps
                profit_touch_idx = profit_touches.idxmax() if profit_touches.any() else None
                stop_touch_idx = stop_touches.idxmax() if stop_touches.any() else None
                time_barrier_idx = future_prices.index[-1]  # Last available price
                
                # Determine which barrier was hit first
                touch_times = []
                if profit_touch_idx and profit_touches[profit_touch_idx]:
                    touch_times.append((profit_touch_idx, 'profit'))
                if stop_touch_idx and stop_touches[stop_touch_idx]:
                    touch_times.append((stop_touch_idx, 'stop'))
                
                # Add time barrier
                touch_times.append((time_barrier_idx, 'time'))
                
                # Sort by timestamp to find first touch
                touch_times.sort(key=lambda x: x[0])
                first_touch_time, barrier_type = touch_times[0]
                
                # Get exit price
                exit_price = future_prices[first_touch_time]
                
                # Calculate return
                raw_return = (exit_price - entry_price) / entry_price
                
                # Apply side if provided
                if side is not None and timestamp in side.index:
                    position_side = side[timestamp]
                    signed_return = raw_return * position_side
                else:
                    signed_return = raw_return
                    position_side = np.sign(raw_return)  # Infer side from return
                
                # Generate label based on barrier hit
                if barrier_type == 'profit':
                    label = 1 if signed_return > 0 else -1
                elif barrier_type == 'stop':
                    label = -1 if signed_return < 0 else 1
                else:  # time barrier
                    # Use return magnitude and direction
                    if abs(signed_return) < 0.001:  # Very small return
                        label = 0
                    else:
                        label = 1 if signed_return > 0 else -1
                
                # Calculate holding period
                holding_period = (first_touch_time - timestamp).total_seconds() / 60  # minutes
                
                results.append({
                    'timestamp': timestamp,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'exit_time': first_touch_time,
                    'barrier_hit': barrier_type,
                    'raw_return': raw_return,
                    'signed_return': signed_return,
                    'label': label,
                    'side': position_side,
                    'holding_period': holding_period,
                    'profit_barrier': profit_barrier,
                    'stop_barrier': stop_barrier
                })
                
            except Exception as e:
                self.logger.warning(f"Error processing barrier at {timestamp}: {e}")
                continue
        
        if not results:
            self.logger.warning("No valid labels generated")
            return pd.DataFrame()
        
        labels_df = pd.DataFrame(results)
        labels_df.set_index('timestamp', inplace=True)
        
        return labels_df
    
    def apply_embargo(self, labels_df: pd.DataFrame) -> pd.DataFrame:
        """Apply embargo to prevent overlapping labels
        
        Args:
            labels_df: DataFrame with labels from apply_triple_barrier
        
        Returns:
            DataFrame with embargo applied
        """
        if self.embargo_periods <= 0:
            return labels_df
        
        if labels_df.empty:
            return labels_df
        
        # Verificar se as colunas necessárias existem
        required_columns = ['exit_time']
        missing_columns = [col for col in required_columns if col not in labels_df.columns]
        
        if missing_columns:
            self.logger.warning(f"Colunas ausentes para embargo: {missing_columns}")
            # Se exit_time não existe, usar o índice como proxy
            if 'exit_time' not in labels_df.columns:
                self.logger.info("Usando índice como proxy para exit_time")
                labels_df_copy = labels_df.copy()
                labels_df_copy['exit_time'] = labels_df_copy.index
                return self._apply_embargo_with_exit_time(labels_df_copy)
        
        return self._apply_embargo_with_exit_time(labels_df)
    
    def _apply_embargo_with_exit_time(self, labels_df: pd.DataFrame) -> pd.DataFrame:
        """Helper function to apply embargo with exit_time column"""
        # Sort by timestamp
        labels_sorted = labels_df.sort_index()
        
        # Apply embargo
        embargoed_indices = []
        last_exit_time = None
        
        for idx, row in labels_sorted.iterrows():
            if last_exit_time is None:
                # First label, always include
                embargoed_indices.append(idx)
                last_exit_time = row['exit_time']
            else:
                # Check if enough time has passed since last exit
                embargo_end = last_exit_time + pd.Timedelta(minutes=self.embargo_periods)
                
                if idx >= embargo_end:
                    embargoed_indices.append(idx)
                    last_exit_time = row['exit_time']
        
        embargoed_df = labels_sorted.loc[embargoed_indices]
        
        # Remover a coluna exit_time se foi adicionada como proxy
        if 'exit_time' in embargoed_df.columns and 'exit_time' not in labels_df.columns:
            embargoed_df = embargoed_df.drop('exit_time', axis=1)
        
        self.logger.info(f"Embargo applied: {len(labels_sorted)} -> {len(embargoed_df)} labels")
        
        return embargoed_df
    
    def generate_labels(self, ohlcv_data: pd.DataFrame, 
                       side_predictions: Optional[pd.Series] = None) -> pd.DataFrame:
        """Complete pipeline to generate triple barrier labels
        
        Args:
            ohlcv_data: OHLCV DataFrame
            side_predictions: Optional side predictions
        
        Returns:
            DataFrame with final labels
        """
        self.logger.info(f"Generating triple barrier labels for {len(ohlcv_data)} records")
        
        # Extract prices
        prices = ohlcv_data['close']
        
        # Calculate volatility measure (ATR)
        if all(col in ohlcv_data.columns for col in ['high', 'low', 'close']):
            volatility = calculate_atr(
                ohlcv_data['high'], 
                ohlcv_data['low'], 
                ohlcv_data['close'],
                window=14
            )
        else:
            # Fallback to rolling standard deviation
            returns = prices.pct_change()
            volatility = returns.rolling(window=20).std() * prices
        
        # Remove NaN values
        valid_mask = ~(prices.isna() | volatility.isna())
        prices_clean = prices[valid_mask]
        volatility_clean = volatility[valid_mask]
        
        if len(prices_clean) < self.horizon:
            self.logger.error(f"Insufficient data: {len(prices_clean)} < {self.horizon}")
            return pd.DataFrame()
        
        # Calculate barriers
        barriers = self.calculate_barriers(prices_clean, volatility_clean)
        
        # Apply triple barrier method
        labels_df = self.apply_triple_barrier(
            prices_clean, 
            barriers, 
            side_predictions
        )
        
        if labels_df.empty:
            self.logger.warning("No labels generated")
            return pd.DataFrame()
        
        # Apply embargo
        final_labels = self.apply_embargo(labels_df)
        
        # Add label statistics
        self._log_label_statistics(final_labels)
        
        return final_labels
    
    def _log_label_statistics(self, labels_df: pd.DataFrame):
        """Log statistics about generated labels"""
        if labels_df.empty:
            return
        
        total_labels = len(labels_df)
        
        # Label distribution
        label_counts = labels_df['label'].value_counts().sort_index()
        label_pct = (label_counts / total_labels * 100).round(1)
        
        # Barrier hit distribution
        barrier_counts = labels_df['barrier_hit'].value_counts()
        barrier_pct = (barrier_counts / total_labels * 100).round(1)
        
        # Return statistics
        return_stats = labels_df['signed_return'].describe()
        
        # Holding period statistics
        holding_stats = labels_df['holding_period'].describe()
        
        self.logger.info(f"Label Statistics:")
        self.logger.info(f"  Total labels: {total_labels}")
        self.logger.info(f"  Label distribution: {dict(zip(label_counts.index, label_pct.values))}")
        self.logger.info(f"  Barrier hits: {dict(zip(barrier_counts.index, barrier_pct.values))}")
        self.logger.info(f"  Return stats - Mean: {return_stats['mean']:.4f}, Std: {return_stats['std']:.4f}")
        self.logger.info(f"  Holding period - Mean: {holding_stats['mean']:.1f}min, Max: {holding_stats['max']:.1f}min")
    
    def generate_meta_labels(self, primary_labels: pd.DataFrame, 
                           features: pd.DataFrame,
                           threshold: float = 0.55) -> pd.DataFrame:
        """Generate meta-labels for bet sizing
        
        Args:
            primary_labels: Primary model labels
            features: Feature matrix
            threshold: Confidence threshold for meta-labeling
        
        Returns:
            DataFrame with meta-labels (0 = no bet, 1 = bet)
        """
        # Align features with labels
        aligned_features = features.reindex(primary_labels.index).fillna(method='ffill')
        
        # Simple meta-labeling based on return magnitude and volatility
        meta_labels = pd.DataFrame(index=primary_labels.index)
        
        # Calculate expected return magnitude
        return_magnitude = primary_labels['signed_return'].abs()
        
        # Calculate recent volatility
        if 'close' in aligned_features.columns:
            recent_vol = aligned_features['close'].pct_change().rolling(20).std()
        else:
            recent_vol = pd.Series(0.01, index=primary_labels.index)  # Default volatility
        
        # Meta-label: bet if expected return > threshold * volatility
        expected_return_ratio = return_magnitude / (recent_vol + 1e-8)
        meta_labels['meta_label'] = (expected_return_ratio > threshold).astype(int)
        
        # Additional filters
        # Don't bet if holding period is too short (< 5 minutes)
        short_holding = primary_labels['holding_period'] < 5
        meta_labels.loc[short_holding, 'meta_label'] = 0
        
        # Don't bet if return is too small (< 0.1%)
        small_return = return_magnitude < 0.001
        meta_labels.loc[small_return, 'meta_label'] = 0
        
        bet_rate = meta_labels['meta_label'].mean()
        self.logger.info(f"Meta-labeling: {bet_rate:.2%} of samples labeled as 'bet'")
        
        return meta_labels
    
    def create_sample_weights(self, labels_df: pd.DataFrame, 
                            method: str = 'time_decay') -> pd.Series:
        """Create sample weights for training
        
        Args:
            labels_df: DataFrame with labels
            method: Weighting method ('uniform', 'time_decay', 'return_based')
        
        Returns:
            Series with sample weights
        """
        if method == 'uniform':
            weights = pd.Series(1.0, index=labels_df.index)
        
        elif method == 'time_decay':
            # More recent samples get higher weights
            time_diff = (labels_df.index.max() - labels_df.index).total_seconds()
            max_time_diff = time_diff.max()
            
            # Exponential decay with half-life of 30 days
            half_life_seconds = 30 * 24 * 3600
            decay_factor = np.exp(-0.693 * time_diff / half_life_seconds)
            weights = pd.Series(decay_factor, index=labels_df.index)
        
        elif method == 'return_based':
            # Weight by absolute return (higher returns get more weight)
            abs_returns = labels_df['signed_return'].abs()
            weights = abs_returns / abs_returns.mean()
            weights = weights.clip(0.1, 5.0)  # Limit extreme weights
        
        else:
            raise ValueError(f"Unknown weighting method: {method}")
        
        # Normalize weights to sum to number of samples
        weights = weights * len(weights) / weights.sum()
        
        return weights
    
    def split_labels_by_time(self, labels_df: pd.DataFrame, 
                           train_ratio: float = 0.7,
                           val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split labels by time (no data leakage)
        
        Args:
            labels_df: DataFrame with labels
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
        
        Returns:
            Tuple of (train, validation, test) DataFrames
        """
        # Sort by timestamp
        sorted_labels = labels_df.sort_index()
        
        n_total = len(sorted_labels)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_df = sorted_labels.iloc[:n_train]
        val_df = sorted_labels.iloc[n_train:n_train + n_val]
        test_df = sorted_labels.iloc[n_train + n_val:]
        
        self.logger.info(f"Time-based split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        return train_df, val_df, test_df