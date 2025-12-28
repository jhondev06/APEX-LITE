"""MetaTrader 5 Data Loader for APEX-Lite"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List
import logging

from ..utils import setup_logger

class MT5DataLoader:
    """Data loader for MetaTrader 5"""
    
    def __init__(self):
        self.logger = setup_logger(f"{__name__}.MT5DataLoader")
        
    def initialize(self) -> bool:
        """Initialize MT5 connection if not already connected"""
        if not mt5.initialize():
            self.logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False
        return True
        
    def download_data(self, symbol: str, timeframe: str, 
                     start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """
        Download historical data from MT5
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe string (e.g., "1m", "1h", "1d")
            start_date: Start datetime
            end_date: End datetime
            
        Returns:
            DataFrame with OHLCV data or None
        """
        if not self.initialize():
            return None
            
        # Map timeframe string to MT5 constant
        tf_map = {
            "1m": mt5.TIMEFRAME_M1,
            "5m": mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "30m": mt5.TIMEFRAME_M30,
            "1h": mt5.TIMEFRAME_H1,
            "4h": mt5.TIMEFRAME_H4,
            "1d": mt5.TIMEFRAME_D1,
        }
        
        mt5_tf = tf_map.get(timeframe)
        if not mt5_tf:
            self.logger.error(f"Unsupported timeframe: {timeframe}")
            return None
            
        try:
            # Ensure symbol is selected
            if not mt5.symbol_select(symbol, True):
                self.logger.error(f"Symbol {symbol} not found")
                return None
                
            # Download data
            rates = mt5.copy_rates_range(symbol, mt5_tf, start_date, end_date)
            
            if rates is None or len(rates) == 0:
                self.logger.warning(f"No data found for {symbol}")
                return None
                
            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Rename columns to match APEX-Lite standard
            df = df.rename(columns={
                'time': 'timestamp',
                'tick_volume': 'volume',
                'real_volume': 'volume_real'
            })
            
            # Set index
            df = df.set_index('timestamp')
            
            # Select required columns
            cols = ['open', 'high', 'low', 'close', 'volume']
            df = df[cols]
            
            self.logger.info(f"Downloaded {len(df)} rows for {symbol}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error downloading data: {e}")
            return None
        finally:
            mt5.shutdown()

    def get_available_symbols(self) -> List[str]:
        """Get list of available symbols"""
        if not self.initialize():
            return []
            
        symbols = mt5.symbols_get()
        return [s.name for s in symbols] if symbols else []
