"""Script to verify MT5 connection and data retrieval"""

import sys
import os
from pathlib import Path
import asyncio
import logging

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from apex_lite.execution.mt5_broker import MT5Broker, BrokerConfig
from apex_lite.ingest.mt5_loader import MT5DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MT5Test")

async def test_broker():
    logger.info("Testing MT5 Broker...")
    
    config = BrokerConfig(
        broker_name="mt5",
        account_id="0", # Replace with real ID if needed
        api_key="", # Path
        api_secret="", # Password
        api_passphrase="" # Server
    )
    
    broker = MT5Broker(config)
    
    if await broker.connect():
        logger.info(" Broker connected successfully!")
        
        account = await broker.get_account_info()
        if account:
            logger.info(f" Account Info: {account.account_id} - Balance: {account.cash_balance} {account.currency}")
        else:
            logger.error(" Failed to get account info")
            
        # Test market data
        symbol = "EURUSD" # Common forex symbol
        logger.info(f" Fetching market data for {symbol}...")
        data = await broker.get_market_data(symbol)
        if data:
            logger.info(f" Market Data: {symbol} - Bid: {data.bid}, Ask: {data.ask}")
        else:
            logger.warning(f" Failed to get market data for {symbol} (Market might be closed or symbol invalid)")
            
        await broker.disconnect()
    else:
        logger.error(" Broker connection failed")

def test_loader():
    logger.info("\nTesting MT5 Data Loader...")
    loader = MT5DataLoader()
    
    if loader.initialize():
        logger.info(" Loader initialized")
        
        symbols = loader.get_available_symbols()
        logger.info(f" Available symbols: {len(symbols)}")
        if symbols:
            logger.info(f" First 5 symbols: {symbols[:5]}")
            
        # Test download
        symbol = "EURUSD"
        logger.info(f" Downloading data for {symbol}...")
        from datetime import datetime, timedelta
        end = datetime.now()
        start = end - timedelta(days=1)
        
        df = loader.download_data(symbol, "1h", start, end)
        if df is not None:
            logger.info(f" Downloaded {len(df)} rows")
            print(df.head())
        else:
            logger.warning(f" Failed to download data for {symbol}")
            
    else:
        logger.error(" Loader initialization failed")

if __name__ == "__main__":
    # Run loader test (synchronous)
    test_loader()
    
    # Run broker test (async)
    asyncio.run(test_broker())
