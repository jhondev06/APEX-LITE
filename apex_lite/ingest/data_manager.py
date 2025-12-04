"""Data Manager for APEX-Lite Trading System"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..utils.config import Config
from ..utils.logger import setup_logger
from ..utils.data_utils import validate_data, clean_data
from .binance_vision import BinanceVisionDownloader
from .data_processor import DataProcessor


class DataManager:
    """Manages data ingestion, processing, and storage for the trading system"""
    
    def __init__(self, config: Optional[Config] = None, data_path: Optional[str] = None):
        self.config = config or Config()
        self.logger = setup_logger(f"{__name__}.DataManager")
        
        # Data paths
        if data_path:
            self.data_path = Path(data_path)
        else:
            self.data_path = Path(self.config.data.data_path) / "raw"
        
        self.processed_path = Path(self.config.data.data_path) / "processed"
        
        # Create directories
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.processed_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.downloader = BinanceVisionDownloader(self.config)
        self.processor = DataProcessor(self.config)
        
        # Data cache
        self._data_cache: Dict[str, pd.DataFrame] = {}
        self._cache_timestamps: Dict[str, datetime] = {}
        self.cache_ttl_minutes = 30
        
        # Thread pool for async operations
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def ensure_data(self, symbol: str, timeframe: str = '1h', 
                         lookback_days: int = 365) -> bool:
        """Ensure data is available for the given symbol and timeframe
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            timeframe: Data timeframe (e.g., '1h', '1d')
            lookback_days: Number of days to look back
            
        Returns:
            True if data is available, False otherwise
        """
        try:
            self.logger.info(f"Ensuring data for {symbol} ({timeframe}, {lookback_days} days)")
            
            # Check if data already exists
            data_file = self._get_data_file_path(symbol, timeframe)
            
            if data_file.exists():
                # Check if data is recent enough
                df = pd.read_parquet(data_file)
                if len(df) > 0:
                    last_date = pd.to_datetime(df.index[-1])
                    days_old = (datetime.now() - last_date).days
                    
                    if days_old <= 1:  # Data is recent
                        self.logger.info(f"Recent data found for {symbol}")
                        return True
            
            # Download missing data
            success = await self._download_data(symbol, timeframe, lookback_days)
            if success:
                # Process the data
                await self._process_data(symbol, timeframe)
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to ensure data for {symbol}: {e}")
            return False
    
    async def get_data(self, symbol: str, timeframe: str = '1h', 
                      lookback_days: Optional[int] = None) -> Optional[pd.DataFrame]:
        """Get processed data for a symbol
        
        Args:
            symbol: Trading symbol
            timeframe: Data timeframe
            lookback_days: Number of days to include (None for all)
            
        Returns:
            DataFrame with OHLCV data or None if not available
        """
        try:
            # Check cache first
            cache_key = f"{symbol}_{timeframe}"
            if self._is_cache_valid(cache_key):
                df = self._data_cache[cache_key].copy()
            else:
                # Load from file
                data_file = self._get_processed_file_path(symbol, timeframe)
                if not data_file.exists():
                    self.logger.warning(f"No processed data found for {symbol} ({timeframe})")
                    return None
                
                df = pd.read_parquet(data_file)
                
                # Update cache
                self._data_cache[cache_key] = df.copy()
                self._cache_timestamps[cache_key] = datetime.now()
            
            # Filter by lookback days if specified
            if lookback_days:
                cutoff_date = datetime.now() - timedelta(days=lookback_days)
                df = df[df.index >= cutoff_date]
            
            self.logger.info(f"Retrieved {len(df)} records for {symbol} ({timeframe})")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to get data for {symbol}: {e}")
            return None
    
    async def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get the latest price for a symbol
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Latest close price or None if not available
        """
        try:
            df = await self.get_data(symbol, '1h', lookback_days=1)
            if df is not None and len(df) > 0:
                return float(df['close'].iloc[-1])
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to get latest price for {symbol}: {e}")
            return None
    
    def get_available_symbols(self) -> List[str]:
        """Get list of available symbols
        
        Returns:
            List of symbol names
        """
        symbols = set()
        
        # Check processed data directory
        if self.processed_path.exists():
            for file_path in self.processed_path.glob('*.parquet'):
                # Extract symbol from filename (format: SYMBOL_TIMEFRAME.parquet)
                parts = file_path.stem.split('_')
                if len(parts) >= 2:
                    symbol = '_'.join(parts[:-1])  # Handle symbols with underscores
                    symbols.add(symbol)
        
        return sorted(list(symbols))
    
    def get_available_timeframes(self, symbol: str) -> List[str]:
        """Get available timeframes for a symbol
        
        Args:
            symbol: Trading symbol
            
        Returns:
            List of available timeframes
        """
        timeframes = []
        
        if self.processed_path.exists():
            pattern = f"{symbol}_*.parquet"
            for file_path in self.processed_path.glob(pattern):
                # Extract timeframe from filename
                parts = file_path.stem.split('_')
                if len(parts) >= 2:
                    timeframe = parts[-1]
                    timeframes.append(timeframe)
        
        return sorted(timeframes)
    
    async def _download_data(self, symbol: str, timeframe: str, lookback_days: int) -> bool:
        """Download raw data for a symbol"""
        try:
            self.logger.info(f"Downloading data for {symbol} ({timeframe})")
            
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days)
            
            # Download data using BinanceVisionDownloader
            success = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self.downloader.download_klines,
                symbol, timeframe, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')
            )
            
            return success
            
        except Exception as e:
            self.logger.error(f"Failed to download data for {symbol}: {e}")
            return False
    
    async def _process_data(self, symbol: str, timeframe: str) -> bool:
        """Process raw data for a symbol"""
        try:
            # Load raw data
            raw_file = self._get_data_file_path(symbol, timeframe)
            if not raw_file.exists():
                self.logger.error(f"Raw data file not found: {raw_file}")
                return False
            
            df = pd.read_parquet(raw_file)
            
            # Process data
            processed_df = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self.processor.process_single_symbol,
                df, symbol
            )
            
            # Save processed data
            processed_file = self._get_processed_file_path(symbol, timeframe)
            processed_df.to_parquet(processed_file)
            
            self.logger.info(f"Processed data saved to {processed_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to process data for {symbol}: {e}")
            return False
    
    def _get_data_file_path(self, symbol: str, timeframe: str) -> Path:
        """Get path for raw data file"""
        return self.data_path / f"{symbol}_{timeframe}.parquet"
    
    def _get_processed_file_path(self, symbol: str, timeframe: str) -> Path:
        """Get path for processed data file"""
        return self.processed_path / f"{symbol}_{timeframe}.parquet"
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached data is still valid"""
        if cache_key not in self._data_cache:
            return False
        
        if cache_key not in self._cache_timestamps:
            return False
        
        age_minutes = (datetime.now() - self._cache_timestamps[cache_key]).total_seconds() / 60
        return age_minutes < self.cache_ttl_minutes
    
    def clear_cache(self):
        """Clear the data cache"""
        self._data_cache.clear()
        self._cache_timestamps.clear()
        self.logger.info("Data cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about the current cache state"""
        return {
            'cached_datasets': list(self._data_cache.keys()),
            'cache_sizes': {k: len(v) for k, v in self._data_cache.items()},
            'cache_timestamps': {k: v.isoformat() for k, v in self._cache_timestamps.items()}
        }
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)