"""CCXT data loader for APEX-Lite crypto ingest"""

import pandas as pd
from datetime import datetime, timedelta
from typing import List, Optional
import ccxt.async_support as ccxt

from ..utils import setup_logger, Config


class CCXTDataLoader:
    """Download live historical data (candles) from CCXT for Signal Generation"""
    
    def __init__(self, config: Config, exchange_id: str = 'binance'):
        self.config = config
        self.logger = setup_logger(__name__)
        
        exchange_class = getattr(ccxt, exchange_id)
        self.exchange = exchange_class({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
        
    async def get_recent_candles(self, symbol: str, timeframe: str = '4h', limit: int = 300) -> Optional[pd.DataFrame]:
        """Fetch latest OHLCV data to feed to TechnicalFeatures pipeline
        
        Args:
            symbol: Trading symbol (e.g. BTCUSDT)
            timeframe: Candle interval (e.g. 1m, 1h, 4h, 1d)
            limit: Number of candles to return
            
        Returns:
            DataFrame with OHLCV data ready for feature generation
        """
        try:
            # Format symbol for CCXT if necessary (BTCUSDT -> BTC/USDT)
            ccxt_sym = symbol
            if "/" not in symbol and len(symbol) > 4:
                if symbol.endswith("USDT"):
                    ccxt_sym = f"{symbol[:-4]}/USDT"
                elif symbol.endswith("USD"):
                    ccxt_sym = f"{symbol[:-3]}/USD"
            
            # Fetch ohlcv directly
            ohlcv = await self.exchange.fetch_ohlcv(ccxt_sym, timeframe, limit=limit)
            
            if not ohlcv:
                self.logger.warning(f"No data returned for {ccxt_sym} timeframe {timeframe}")
                return None
                
            # Parse to DataFrame
            # Column order from CCXT: [ timestamp, open, high, low, close, volume ]
            df = pd.DataFrame(ohlcv, columns=['time', 'open', 'high', 'low', 'close', 'volume'])
            
            # Format index to match system expectations
            df['time'] = pd.to_datetime(df['time'], unit='ms')
            df.set_index('time', inplace=True)
            df.sort_index(inplace=True)
            
            self.logger.info(f"Loaded {len(df)} candles for {symbol} ({timeframe})")
            return df
            
        except Exception as e:
            self.logger.error(f"Error fetching candles for {symbol}: {e}")
            return None
        finally:
            await self.exchange.close()
