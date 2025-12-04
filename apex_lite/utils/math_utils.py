"""Mathematical utilities for APEX-Lite"""

import numpy as np
import pandas as pd
from typing import Union, Tuple, Optional, List
from scipy import stats
from sklearn.preprocessing import StandardScaler, RobustScaler


def calculate_returns(prices: pd.Series, 
                     periods: Union[int, List[int]] = 1,
                     method: str = 'log') -> Union[pd.Series, pd.DataFrame]:
    """Calculate returns for given periods
    
    Args:
        prices: Price series
        periods: Period(s) for return calculation
        method: 'log' for log returns, 'simple' for simple returns
    
    Returns:
        Returns series or DataFrame (if multiple periods)
    """
    if isinstance(periods, int):
        periods = [periods]
    
    returns_dict = {}
    
    for period in periods:
        if method == 'log':
            ret = np.log(prices / prices.shift(period))
        else:
            ret = prices.pct_change(period)
        
        returns_dict[f'returns_{period}'] = ret
    
    if len(periods) == 1:
        return returns_dict[f'returns_{periods[0]}']
    else:
        return pd.DataFrame(returns_dict, index=prices.index)


def calculate_volatility(returns: pd.Series, 
                        window: int = 20,
                        method: str = 'ewm',
                        alpha: float = 0.1) -> pd.Series:
    """Calculate rolling volatility
    
    Args:
        returns: Returns series
        window: Rolling window size
        method: 'rolling' or 'ewm' (exponentially weighted)
        alpha: Alpha for EWM (ignored for rolling)
    
    Returns:
        Volatility series
    """
    if method == 'ewm':
        vol = returns.ewm(alpha=alpha).std()
    else:
        vol = returns.rolling(window=window).std()
    
    # Annualize (assuming minute data)
    vol_annualized = vol * np.sqrt(365 * 24 * 60)
    
    return vol_annualized


def calculate_atr(high: pd.Series, 
                  low: pd.Series, 
                  close: pd.Series,
                  window: int = 14) -> pd.Series:
    """Calculate Average True Range (ATR)
    
    Args:
        high: High prices
        low: Low prices
        close: Close prices
        window: ATR window
    
    Returns:
        ATR series
    """
    # True Range components
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    
    # True Range
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # ATR using exponential moving average
    atr = tr.ewm(span=window).mean()
    
    return atr


def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Relative Strength Index (RSI)
    
    Args:
        prices: Price series
        window: RSI window
    
    Returns:
        RSI series (0-100)
    """
    delta = prices.diff()
    
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.ewm(span=window).mean()
    avg_loss = loss.ewm(span=window).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_bollinger_bands(prices: pd.Series, 
                              window: int = 20,
                              num_std: float = 2.0) -> pd.DataFrame:
    """Calculate Bollinger Bands
    
    Args:
        prices: Price series
        window: Moving average window
        num_std: Number of standard deviations
    
    Returns:
        DataFrame with upper, middle, lower bands and position
    """
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    
    upper = sma + (std * num_std)
    lower = sma - (std * num_std)
    
    # Calculate position within bands (0 = lower, 0.5 = middle, 1 = upper)
    bb_position = (prices - lower) / (upper - lower)
    bb_position = bb_position.clip(0, 1)
    
    return pd.DataFrame({
        'bb_upper': upper,
        'bb_middle': sma,
        'bb_lower': lower,
        'bb_position': bb_position,
        'bb_width': (upper - lower) / sma  # Normalized width
    }, index=prices.index)


def calculate_keltner_channels(high: pd.Series,
                              low: pd.Series,
                              close: pd.Series,
                              window: int = 20,
                              atr_multiplier: float = 2.0) -> pd.DataFrame:
    """Calculate Keltner Channels
    
    Args:
        high: High prices
        low: Low prices
        close: Close prices
        window: EMA window
        atr_multiplier: ATR multiplier
    
    Returns:
        DataFrame with upper, middle, lower channels
    """
    ema = close.ewm(span=window).mean()
    atr = calculate_atr(high, low, close, window)
    
    upper = ema + (atr * atr_multiplier)
    lower = ema - (atr * atr_multiplier)
    
    return pd.DataFrame({
        'kc_upper': upper,
        'kc_middle': ema,
        'kc_lower': lower,
        'kc_width': (upper - lower) / ema
    }, index=close.index)


def calculate_squeeze_score(bb_data: pd.DataFrame, 
                           kc_data: pd.DataFrame) -> pd.Series:
    """Calculate squeeze score (BB width / KC width)
    
    Args:
        bb_data: Bollinger Bands data
        kc_data: Keltner Channels data
    
    Returns:
        Squeeze score series (< 1 indicates squeeze)
    """
    squeeze_score = bb_data['bb_width'] / kc_data['kc_width']
    return squeeze_score


def calculate_hurst_exponent(prices: pd.Series, window: int = 100) -> pd.Series:
    """Calculate rolling Hurst exponent (simplified version)
    
    Args:
        prices: Price series
        window: Rolling window
    
    Returns:
        Hurst exponent series (0.5 = random walk, >0.5 = trending, <0.5 = mean reverting)
    """
    def hurst_single(ts):
        """Calculate Hurst exponent for a single time series"""
        if len(ts) < 10:
            return 0.5
        
        # Calculate log returns
        returns = np.log(ts / ts.shift(1)).dropna()
        
        if len(returns) < 5:
            return 0.5
        
        # Simplified R/S calculation
        try:
            lags = range(2, min(len(returns) // 4, 20))
            rs_values = []
            
            for lag in lags:
                # Split into chunks
                n_chunks = len(returns) // lag
                if n_chunks < 2:
                    continue
                
                rs_chunk = []
                for i in range(n_chunks):
                    chunk = returns.iloc[i*lag:(i+1)*lag]
                    if len(chunk) < lag:
                        continue
                    
                    # Calculate R/S for chunk
                    mean_chunk = chunk.mean()
                    deviations = (chunk - mean_chunk).cumsum()
                    R = deviations.max() - deviations.min()
                    S = chunk.std()
                    
                    if S > 0:
                        rs_chunk.append(R / S)
                
                if rs_chunk:
                    rs_values.append((lag, np.mean(rs_chunk)))
            
            if len(rs_values) < 3:
                return 0.5
            
            # Linear regression on log-log plot
            lags_log = np.log([x[0] for x in rs_values])
            rs_log = np.log([x[1] for x in rs_values])
            
            slope, _, _, _, _ = stats.linregress(lags_log, rs_log)
            return max(0.0, min(1.0, slope))  # Clamp between 0 and 1
        
        except:
            return 0.5
    
    hurst_values = prices.rolling(window=window).apply(hurst_single, raw=False)
    return hurst_values


def winsorize(data: pd.Series, 
              limits: Tuple[float, float] = (0.01, 0.99)) -> pd.Series:
    """Winsorize data to remove extreme outliers
    
    Args:
        data: Data series
        limits: Lower and upper quantile limits
    
    Returns:
        Winsorized data series
    """
    lower_limit = data.quantile(limits[0])
    upper_limit = data.quantile(limits[1])
    
    return data.clip(lower_limit, upper_limit)


def standardize(data: pd.DataFrame, 
                method: str = 'standard',
                groupby_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Standardize features
    
    Args:
        data: DataFrame to standardize
        method: 'standard' (z-score) or 'robust' (median/MAD)
        groupby_cols: Columns to group by for standardization
    
    Returns:
        Standardized DataFrame
    """
    if groupby_cols:
        # Group-wise standardization
        def standardize_group(group):
            if method == 'robust':
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()
            
            numeric_cols = group.select_dtypes(include=[np.number]).columns
            group_scaled = group.copy()
            
            if len(numeric_cols) > 0:
                group_scaled[numeric_cols] = scaler.fit_transform(group[numeric_cols])
            
            return group_scaled
        
        return data.groupby(groupby_cols).apply(standardize_group)
    
    else:
        # Global standardization
        if method == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        data_scaled = data.copy()
        
        if len(numeric_cols) > 0:
            data_scaled[numeric_cols] = scaler.fit_transform(data[numeric_cols])
        
        return data_scaled


def calculate_vwap(high: pd.Series, 
                   low: pd.Series, 
                   close: pd.Series,
                   volume: pd.Series,
                   window: Optional[int] = None) -> pd.Series:
    """Calculate Volume Weighted Average Price (VWAP)
    
    Args:
        high: High prices
        low: Low prices
        close: Close prices
        volume: Volume
        window: Rolling window (None for cumulative)
    
    Returns:
        VWAP series
    """
    typical_price = (high + low + close) / 3
    volume_price = typical_price * volume
    
    if window:
        vwap = volume_price.rolling(window=window).sum() / volume.rolling(window=window).sum()
    else:
        vwap = volume_price.cumsum() / volume.cumsum()
    
    return vwap


def calculate_cvd(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Calculate Cumulative Volume Delta (simplified)
    
    Args:
        close: Close prices
        volume: Volume
    
    Returns:
        CVD series
    """
    # Simplified CVD: positive volume when price goes up, negative when down
    price_direction = np.sign(close.diff())
    signed_volume = price_direction * volume
    cvd = signed_volume.cumsum()
    
    return cvd


def detect_outliers(data: pd.Series, 
                   method: str = 'iqr',
                   threshold: float = 1.5) -> pd.Series:
    """Detect outliers in data
    
    Args:
        data: Data series
        method: 'iqr', 'zscore', or 'modified_zscore'
        threshold: Threshold for outlier detection
    
    Returns:
        Boolean series indicating outliers
    """
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        outliers = (data < lower_bound) | (data > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs(stats.zscore(data.dropna()))
        outliers = pd.Series(False, index=data.index)
        outliers[data.dropna().index] = z_scores > threshold
    
    elif method == 'modified_zscore':
        median = data.median()
        mad = np.median(np.abs(data - median))
        modified_z_scores = 0.6745 * (data - median) / mad
        outliers = np.abs(modified_z_scores) > threshold
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return outliers