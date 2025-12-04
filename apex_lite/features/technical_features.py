"""Technical features for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
from sklearn.preprocessing import StandardScaler

from ..utils import setup_logger, Config
from ..utils.math_utils import (
    calculate_returns, calculate_volatility, calculate_atr, calculate_rsi,
    calculate_bollinger_bands, calculate_keltner_channels, calculate_squeeze_score,
    calculate_hurst_exponent, calculate_vwap, calculate_cvd, winsorize
)


class TechnicalFeatures:
    """Generate technical features for trading models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(__name__)
        
        # Feature parameters
        self.lookback_periods = config.features.lookback_periods
        self.return_periods = config.features.return_periods
        self.whale_quantile = config.features.whale_quantile
        self.winsorize_limits = config.features.winsorize_limits
    
    def generate_price_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate price-based features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with price features
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        # Basic price features
        features['close'] = ohlcv_data['close']
        features['high'] = ohlcv_data['high']
        features['low'] = ohlcv_data['low']
        features['open'] = ohlcv_data['open']
        
        # Price relationships
        features['hl_ratio'] = ohlcv_data['high'] / ohlcv_data['low']
        features['oc_ratio'] = ohlcv_data['open'] / ohlcv_data['close']
        features['body_size'] = (ohlcv_data['close'] - ohlcv_data['open']) / ohlcv_data['open']
        features['upper_shadow'] = (ohlcv_data['high'] - np.maximum(ohlcv_data['open'], ohlcv_data['close'])) / ohlcv_data['close']
        features['lower_shadow'] = (np.minimum(ohlcv_data['open'], ohlcv_data['close']) - ohlcv_data['low']) / ohlcv_data['close']
        
        # Returns for multiple periods
        for period in self.return_periods:
            returns = calculate_returns(ohlcv_data['close'], period, method='log')
            features[f'return_{period}'] = returns
            
            # Return-based features
            features[f'return_{period}_abs'] = returns.abs()
            features[f'return_{period}_sign'] = np.sign(returns)
        
        # Volatility features
        for window in [5, 10, 20]:
            vol = calculate_volatility(features['return_1'], window=window, method='rolling')
            features[f'volatility_{window}'] = vol
            
            # Volatility ratios
            if window > 5:
                features[f'vol_ratio_{window}_5'] = vol / features['volatility_5']
        
        # Price momentum
        for period in [5, 10, 20]:
            features[f'momentum_{period}'] = ohlcv_data['close'] / ohlcv_data['close'].shift(period) - 1
        
        return features
    
    def generate_technical_indicators(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate technical indicator features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with technical indicators
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        # ATR (Average True Range)
        atr_14 = calculate_atr(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'], window=14)
        features['atr_14'] = atr_14
        features['atr_ratio'] = atr_14 / ohlcv_data['close']
        
        # RSI (Relative Strength Index)
        for period in [14, 21]:
            rsi = calculate_rsi(ohlcv_data['close'], window=period)
            features[f'rsi_{period}'] = rsi
            features[f'rsi_{period}_overbought'] = (rsi > 70).astype(int)
            features[f'rsi_{period}_oversold'] = (rsi < 30).astype(int)
        
        # Bollinger Bands
        bb_data = calculate_bollinger_bands(ohlcv_data['close'], window=20, num_std=2.0)
        features['bb_position'] = bb_data['bb_position']
        features['bb_width'] = bb_data['bb_width']
        features['bb_squeeze'] = (bb_data['bb_width'] < bb_data['bb_width'].rolling(20).quantile(0.2)).astype(int)
        
        # Keltner Channels
        kc_data = calculate_keltner_channels(
            ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'],
            window=20, atr_multiplier=2.0
        )
        features['kc_position'] = (ohlcv_data['close'] - kc_data['kc_lower']) / (kc_data['kc_upper'] - kc_data['kc_lower'])
        features['kc_width'] = kc_data['kc_width']
        
        # Squeeze indicator
        squeeze_score = calculate_squeeze_score(bb_data, kc_data)
        features['squeeze_score'] = squeeze_score
        features['in_squeeze'] = (squeeze_score < 1.0).astype(int)
        
        # Moving averages
        for period in [5, 10, 20, 50]:
            sma = ohlcv_data['close'].rolling(window=period).mean()
            ema = ohlcv_data['close'].ewm(span=period).mean()
            
            features[f'sma_{period}_ratio'] = ohlcv_data['close'] / sma
            features[f'ema_{period}_ratio'] = ohlcv_data['close'] / ema
            
            # Price position relative to MA
            features[f'above_sma_{period}'] = (ohlcv_data['close'] > sma).astype(int)
            features[f'above_ema_{period}'] = (ohlcv_data['close'] > ema).astype(int)
        
        # MA crossovers
        sma_5 = ohlcv_data['close'].rolling(window=5).mean()
        sma_20 = ohlcv_data['close'].rolling(window=20).mean()
        ema_5 = ohlcv_data['close'].ewm(span=5).mean()
        ema_20 = ohlcv_data['close'].ewm(span=20).mean()
        
        features['sma_crossover'] = ((sma_5 > sma_20) & (sma_5.shift(1) <= sma_20.shift(1))).astype(int)
        features['sma_crossunder'] = ((sma_5 < sma_20) & (sma_5.shift(1) >= sma_20.shift(1))).astype(int)
        features['ema_crossover'] = ((ema_5 > ema_20) & (ema_5.shift(1) <= ema_20.shift(1))).astype(int)
        features['ema_crossunder'] = ((ema_5 < ema_20) & (ema_5.shift(1) >= ema_20.shift(1))).astype(int)
        
        return features
    
    def generate_volume_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate volume-based features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with volume features
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        if 'volume' not in ohlcv_data.columns:
            self.logger.warning("No volume data available")
            return features
        
        volume = ohlcv_data['volume']
        
        # Basic volume features
        features['volume'] = volume
        features['volume_log'] = np.log1p(volume)
        
        # Volume moving averages
        for period in [5, 10, 20]:
            vol_ma = volume.rolling(window=period).mean()
            features[f'volume_ma_{period}'] = vol_ma
            features[f'volume_ratio_{period}'] = volume / vol_ma
            
            # Volume percentiles
            vol_percentile = volume.rolling(window=period*5).rank(pct=True)
            features[f'volume_percentile_{period*5}'] = vol_percentile
        
        # Volume spikes
        vol_ma_20 = volume.rolling(window=20).mean()
        vol_std_20 = volume.rolling(window=20).std()
        features['volume_spike'] = ((volume > vol_ma_20 + 2*vol_std_20)).astype(int)
        
        # Whale detection (high volume quantile)
        features['is_whale'] = (volume >= volume.rolling(window=100).quantile(self.whale_quantile)).astype(int)
        
        # VWAP features
        vwap = calculate_vwap(
            ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'], volume
        )
        features['vwap_ratio'] = ohlcv_data['close'] / vwap
        features['above_vwap'] = (ohlcv_data['close'] > vwap).astype(int)
        
        # Volume-weighted returns
        returns = ohlcv_data['close'].pct_change()
        for period in [5, 10, 20]:
            vol_weights = volume.rolling(window=period)
            vol_weighted_return = (returns * volume).rolling(window=period).sum() / vol_weights.sum()
            features[f'vol_weighted_return_{period}'] = vol_weighted_return
        
        # Cumulative Volume Delta (simplified)
        cvd = calculate_cvd(ohlcv_data['close'], volume)
        features['cvd'] = cvd
        features['cvd_slope'] = cvd.diff(5) / 5  # 5-period slope
        
        return features
    
    def generate_microstructure_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate microstructure features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with microstructure features
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        # Price impact features
        returns = ohlcv_data['close'].pct_change()
        
        if 'volume' in ohlcv_data.columns:
            volume = ohlcv_data['volume']
            
            # Kyle's Lambda (price impact)
            for period in [10, 20]:
                # Simplified Kyle's lambda: |return| / volume
                kyle_lambda = returns.abs().rolling(window=period).mean() / (volume.rolling(window=period).mean() + 1e-8)
                features[f'kyle_lambda_{period}'] = kyle_lambda
            
            # Amihud illiquidity measure
            for period in [10, 20]:
                amihud = (returns.abs() / (volume * ohlcv_data['close'])).rolling(window=period).mean()
                features[f'amihud_{period}'] = amihud
        
        # Bid-ask spread proxy (high-low spread)
        spread_proxy = (ohlcv_data['high'] - ohlcv_data['low']) / ohlcv_data['close']
        features['spread_proxy'] = spread_proxy
        features['spread_ma_10'] = spread_proxy.rolling(window=10).mean()
        
        # Price efficiency measures
        # Variance ratio test (simplified)
        for period in [5, 10]:
            var_1 = returns.rolling(window=period).var()
            var_k = returns.rolling(window=period*2).var()
            variance_ratio = var_k / (2 * var_1 + 1e-8)
            features[f'variance_ratio_{period}'] = variance_ratio
        
        # Hurst exponent (trend vs mean reversion)
        hurst = calculate_hurst_exponent(ohlcv_data['close'], window=100)
        features['hurst_exponent'] = hurst
        features['is_trending'] = (hurst > 0.55).astype(int)
        features['is_mean_reverting'] = (hurst < 0.45).astype(int)
        
        # Autocorrelation features
        for lag in [1, 2, 5]:
            autocorr = returns.rolling(window=50).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else 0, raw=False
            )
            features[f'return_autocorr_lag_{lag}'] = autocorr
        
        return features
    
    def generate_regime_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate regime detection features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with regime features
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        returns = ohlcv_data['close'].pct_change()
        
        # Volatility regimes
        vol_20 = returns.rolling(window=20).std()
        vol_100 = returns.rolling(window=100).std()
        
        features['vol_regime'] = vol_20 / vol_100
        features['high_vol_regime'] = (vol_20 > vol_100.rolling(window=50).quantile(0.8)).astype(int)
        features['low_vol_regime'] = (vol_20 < vol_100.rolling(window=50).quantile(0.2)).astype(int)
        
        # Trend regimes
        sma_20 = ohlcv_data['close'].rolling(window=20).mean()
        sma_50 = ohlcv_data['close'].rolling(window=50).mean()
        
        features['trend_strength'] = (sma_20 - sma_50) / sma_50
        features['uptrend_regime'] = (sma_20 > sma_50).astype(int)
        features['downtrend_regime'] = (sma_20 < sma_50).astype(int)
        
        # Market stress indicators
        # Large moves (> 2 std)
        vol_threshold = returns.rolling(window=50).std() * 2
        features['large_move'] = (returns.abs() > vol_threshold).astype(int)
        
        # Consecutive moves in same direction
        return_sign = np.sign(returns)
        consecutive_up = (return_sign.rolling(window=3).sum() == 3).astype(int)
        consecutive_down = (return_sign.rolling(window=3).sum() == -3).astype(int)
        
        features['consecutive_up'] = consecutive_up
        features['consecutive_down'] = consecutive_down
        
        # Gap detection
        gap = (ohlcv_data['open'] - ohlcv_data['close'].shift(1)) / ohlcv_data['close'].shift(1)
        features['gap_up'] = (gap > 0.005).astype(int)  # > 0.5% gap
        features['gap_down'] = (gap < -0.005).astype(int)  # < -0.5% gap
        
        return features
    
    def generate_time_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate time-based features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with time features
        """
        features = pd.DataFrame(index=ohlcv_data.index)
        
        # Basic time features
        features['hour'] = ohlcv_data.index.hour
        features['day_of_week'] = ohlcv_data.index.dayofweek
        features['day_of_month'] = ohlcv_data.index.day
        features['month'] = ohlcv_data.index.month
        
        # Market session indicators (assuming UTC)
        # Asian session: 00:00-08:00 UTC
        # European session: 08:00-16:00 UTC
        # US session: 16:00-00:00 UTC
        features['asian_session'] = ((features['hour'] >= 0) & (features['hour'] < 8)).astype(int)
        features['european_session'] = ((features['hour'] >= 8) & (features['hour'] < 16)).astype(int)
        features['us_session'] = ((features['hour'] >= 16) | (features['hour'] < 0)).astype(int)
        
        # Weekend indicator
        features['is_weekend'] = features['day_of_week'].isin([5, 6]).astype(int)
        
        # Market open/close proximity (for traditional markets)
        # This is more relevant for stocks, but can be adapted
        features['market_open_hour'] = (features['hour'] == 9).astype(int)  # 9 AM
        features['market_close_hour'] = (features['hour'] == 16).astype(int)  # 4 PM
        
        # Cyclical encoding for continuous time features
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        
        return features
    
    def generate_all_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """Generate all technical features
        
        Args:
            ohlcv_data: OHLCV DataFrame
        
        Returns:
            DataFrame with all features
        """
        self.logger.info(f"Generating features for {len(ohlcv_data)} records")
        
        # Generate feature groups
        price_features = self.generate_price_features(ohlcv_data)
        technical_features = self.generate_technical_indicators(ohlcv_data)
        volume_features = self.generate_volume_features(ohlcv_data)
        microstructure_features = self.generate_microstructure_features(ohlcv_data)
        regime_features = self.generate_regime_features(ohlcv_data)
        time_features = self.generate_time_features(ohlcv_data)
        
        # Combine all features
        all_features = pd.concat([
            price_features,
            technical_features,
            volume_features,
            microstructure_features,
            regime_features,
            time_features
        ], axis=1)
        
        # Remove duplicate columns
        all_features = all_features.loc[:, ~all_features.columns.duplicated()]
        
        self.logger.info(f"Generated {len(all_features.columns)} features")
        
        return all_features
    
    def clean_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess features
        
        Args:
            features: Raw features DataFrame
        
        Returns:
            Cleaned features DataFrame
        """
        cleaned_features = features.copy()
        
        # Handle infinite values
        cleaned_features = cleaned_features.replace([np.inf, -np.inf], np.nan)
        
        # Winsorize extreme values
        numeric_cols = cleaned_features.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in ['hour', 'day_of_week', 'day_of_month', 'month']:  # Skip time features
                cleaned_features[col] = winsorize(
                    cleaned_features[col], 
                    limits=self.winsorize_limits
                )
        
        # Forward fill missing values (limited)
        cleaned_features = cleaned_features.fillna(method='ffill', limit=5)
        
        # Fill remaining NaN with median
        for col in numeric_cols:
            if cleaned_features[col].isna().any():
                median_val = cleaned_features[col].median()
                cleaned_features[col] = cleaned_features[col].fillna(median_val)
        
        # Remove features with too many missing values (>50%)
        missing_pct = cleaned_features.isna().mean()
        cols_to_drop = missing_pct[missing_pct > 0.5].index
        
        if len(cols_to_drop) > 0:
            self.logger.warning(f"Dropping {len(cols_to_drop)} features with >50% missing values")
            cleaned_features = cleaned_features.drop(columns=cols_to_drop)
        
        # Remove constant features
        constant_features = []
        for col in cleaned_features.columns:
            if cleaned_features[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            self.logger.warning(f"Dropping {len(constant_features)} constant features")
            cleaned_features = cleaned_features.drop(columns=constant_features)
        
        self.logger.info(f"Feature cleaning: {len(features.columns)} -> {len(cleaned_features.columns)} features")
        
        return cleaned_features
    
    def select_features(self, features: pd.DataFrame, 
                       target: pd.Series,
                       method: str = 'correlation',
                       max_features: int = 30) -> List[str]:
        """Select most important features
        
        Args:
            features: Features DataFrame
            target: Target series
            method: Selection method ('correlation', 'mutual_info')
            max_features: Maximum number of features to select
        
        Returns:
            List of selected feature names
        """
        # Align features and target
        aligned_features = features.reindex(target.index).fillna(method='ffill')
        
        if method == 'correlation':
            # Calculate correlation with target
            correlations = aligned_features.corrwith(target).abs().sort_values(ascending=False)
            selected_features = correlations.head(max_features).index.tolist()
        
        elif method == 'mutual_info':
            from sklearn.feature_selection import mutual_info_regression
            
            # Remove non-numeric columns
            numeric_features = aligned_features.select_dtypes(include=[np.number])
            
            # Calculate mutual information
            mi_scores = mutual_info_regression(numeric_features.fillna(0), target)
            mi_df = pd.DataFrame({
                'feature': numeric_features.columns,
                'mi_score': mi_scores
            }).sort_values('mi_score', ascending=False)
            
            selected_features = mi_df.head(max_features)['feature'].tolist()
        
        else:
            raise ValueError(f"Unknown selection method: {method}")
        
        self.logger.info(f"Selected {len(selected_features)} features using {method}")
        
        return selected_features