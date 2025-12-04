#!/usr/bin/env python3
"""
APEX-Lite Label Debugging Script
Diagnostica problemas na geração de labels triple-barrier
"""

import sys
import logging
import traceback
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

# Configure detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('debug_labeling.log')
    ]
)
logger = logging.getLogger(__name__)

def test_imports():
    """Test all required imports"""
    logger.info("=== TESTING IMPORTS ===")
    
    try:
        from apex_lite.utils.config import load_config
        logger.info(" apex_lite.utils.config imported successfully")
    except Exception as e:
        logger.error(f" Failed to import apex_lite.utils.config: {e}")
        return False
    
    try:
        from apex_lite.features.labeling import TripleBarrierLabeling
        logger.info(" apex_lite.features.labeling imported successfully")
    except Exception as e:
        logger.error(f" Failed to import apex_lite.features.labeling: {e}")
        return False
    
    try:
        from apex_lite.utils.math_utils import calculate_atr
        logger.info(" apex_lite.utils.math_utils imported successfully")
    except Exception as e:
        logger.error(f" Failed to import apex_lite.utils.math_utils: {e}")
        return False
    
    try:
        from apex_lite.ingest.binance_vision import BinanceVisionDownloader
        logger.info(" apex_lite.ingest.binance_vision imported successfully")
    except Exception as e:
        logger.error(f" Failed to import apex_lite.ingest.binance_vision: {e}")
        return False
    
    return True

def test_config_loading():
    """Test configuration loading"""
    logger.info("\n=== TESTING CONFIG LOADING ===")
    
    try:
        from apex_lite.utils.config import load_config
        config = load_config()
        logger.info(f" Config loaded successfully")
        logger.info(f" Symbols: {config.data.symbols}")
        logger.info(f" Lookback days: {config.data.lookback_days}")
        logger.info(f" Labeling method: {config.labeling.method}")
        logger.info(f" Horizon: {config.labeling.horizon}")
        logger.info(f" Profit target: {config.labeling.profit_target}")
        logger.info(f" Stop loss: {config.labeling.stop_loss}")
        return config
    except Exception as e:
        logger.error(f" Failed to load config: {e}")
        logger.error(traceback.format_exc())
        return None

def test_data_loading():
    """Test loading sample data"""
    logger.info("\n=== TESTING DATA LOADING ===")
    
    try:
        data_path = Path("data/processed/BTCUSDT.parquet")
        if not data_path.exists():
            logger.error(f" Data file not found: {data_path}")
            return None
        
        # Load full data first to check structure
        full_data = pd.read_parquet(data_path)
        logger.info(f" Full data loaded: {full_data.shape}")
        logger.info(f" Columns: {list(full_data.columns)}")
        logger.info(f" Index type: {type(full_data.index)}")
        logger.info(f" Date range: {full_data.index.min()} to {full_data.index.max()}")
        
        # Load sample data (1000 records)
        sample_data = full_data.head(1000).copy()
        logger.info(f" Sample data loaded: {sample_data.shape}")
        
        # Check for required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in sample_data.columns]
        if missing_cols:
            logger.error(f" Missing required columns: {missing_cols}")
            return None
        
        # Check for NaN values
        nan_counts = sample_data[required_cols].isna().sum()
        logger.info(f" NaN counts: {nan_counts.to_dict()}")
        
        # Check data types
        logger.info(f" Data types: {sample_data[required_cols].dtypes.to_dict()}")
        
        return sample_data
        
    except Exception as e:
        logger.error(f" Failed to load data: {e}")
        logger.error(traceback.format_exc())
        return None

def test_atr_calculation(data):
    """Test ATR calculation isoladamente"""
    logger.info("\n=== TESTING ATR CALCULATION ===")
    
    try:
        from apex_lite.utils.math_utils import calculate_atr
        
        high = data['high']
        low = data['low']
        close = data['close']
        
        logger.info(f" Input data shapes - High: {high.shape}, Low: {low.shape}, Close: {close.shape}")
        logger.info(f" Input data types - High: {high.dtype}, Low: {low.dtype}, Close: {close.dtype}")
        
        # Test with different window sizes
        for window in [14, 20]:
            logger.info(f"\n Testing ATR with window={window}")
            
            atr = calculate_atr(high, low, close, window=window)
            
            logger.info(f" ATR calculated successfully")
            logger.info(f" ATR shape: {atr.shape}")
            logger.info(f" ATR dtype: {atr.dtype}")
            logger.info(f" ATR NaN count: {atr.isna().sum()}")
            logger.info(f" ATR stats: min={atr.min():.6f}, max={atr.max():.6f}, mean={atr.mean():.6f}")
            
            # Check first few values
            logger.info(f" First 5 ATR values: {atr.head().tolist()}")
            logger.info(f" Last 5 ATR values: {atr.tail().tolist()}")
        
        return atr
        
    except Exception as e:
        logger.error(f" Failed to calculate ATR: {e}")
        logger.error(traceback.format_exc())
        return None

def test_labeler_initialization(config):
    """Test TripleBarrierLabeling initialization"""
    logger.info("\n=== TESTING LABELER INITIALIZATION ===")
    
    try:
        from apex_lite.features.labeling import TripleBarrierLabeling
        
        labeler = TripleBarrierLabeling(config)
        logger.info(f" TripleBarrierLabeling initialized successfully")
        logger.info(f" Horizon: {labeler.horizon}")
        logger.info(f" Profit multiplier: {labeler.profit_multiplier}")
        logger.info(f" Stop multiplier: {labeler.stop_multiplier}")
        logger.info(f" Embargo periods: {labeler.embargo_periods}")
        
        return labeler
        
    except Exception as e:
        logger.error(f" Failed to initialize TripleBarrierLabeling: {e}")
        logger.error(traceback.format_exc())
        return None

def test_barrier_calculation(labeler, data, atr):
    """Test barrier calculation"""
    logger.info("\n=== TESTING BARRIER CALCULATION ===")
    
    try:
        prices = data['close']
        volatility = atr
        
        logger.info(f" Input prices shape: {prices.shape}")
        logger.info(f" Input volatility shape: {volatility.shape}")
        
        # Remove NaN values for alignment
        valid_mask = ~(prices.isna() | volatility.isna())
        prices_clean = prices[valid_mask]
        volatility_clean = volatility[valid_mask]
        
        logger.info(f" Clean data shapes - Prices: {prices_clean.shape}, Volatility: {volatility_clean.shape}")
        
        barriers = labeler.calculate_barriers(prices_clean, volatility_clean)
        
        logger.info(f" Barriers calculated successfully")
        logger.info(f" Barriers shape: {barriers.shape}")
        logger.info(f" Barriers columns: {list(barriers.columns)}")
        logger.info(f" Barriers index type: {type(barriers.index)}")
        
        # Check barrier values
        for col in barriers.columns:
            if col != 'time_barrier':
                logger.info(f" {col} stats: min={barriers[col].min():.6f}, max={barriers[col].max():.6f}, mean={barriers[col].mean():.6f}")
        
        # Show first few barriers
        logger.info(f" First 3 barriers:")
        logger.info(barriers.head(3).to_string())
        
        return barriers
        
    except Exception as e:
        logger.error(f" Failed to calculate barriers: {e}")
        logger.error(traceback.format_exc())
        return None

def test_triple_barrier_application(labeler, data, barriers):
    """Test triple barrier method application"""
    logger.info("\n=== TESTING TRIPLE BARRIER APPLICATION ===")
    
    try:
        prices = data['close']
        
        # Remove NaN values and align with barriers
        valid_mask = ~prices.isna()
        prices_clean = prices[valid_mask]
        
        # Align barriers with clean prices
        aligned_barriers = barriers.reindex(prices_clean.index).dropna()
        aligned_prices = prices_clean.reindex(aligned_barriers.index)
        
        logger.info(f" Aligned data shapes - Prices: {aligned_prices.shape}, Barriers: {aligned_barriers.shape}")
        
        # Test with small subset first (100 records)
        test_size = min(100, len(aligned_barriers))
        test_barriers = aligned_barriers.head(test_size)
        test_prices = aligned_prices.head(len(aligned_prices))  # Need full price series for lookforward
        
        logger.info(f" Testing with {test_size} barriers and {len(test_prices)} prices")
        
        labels = labeler.apply_triple_barrier(test_prices, test_barriers)
        
        logger.info(f" Triple barrier applied successfully")
        logger.info(f" Labels shape: {labels.shape}")
        logger.info(f" Labels columns: {list(labels.columns)}")
        
        if not labels.empty:
            # Label distribution
            if 'label' in labels.columns:
                label_counts = labels['label'].value_counts().sort_index()
                logger.info(f" Label distribution: {label_counts.to_dict()}")
            
            # Barrier hit distribution
            if 'barrier_hit' in labels.columns:
                barrier_counts = labels['barrier_hit'].value_counts()
                logger.info(f" Barrier hit distribution: {barrier_counts.to_dict()}")
            
            # Return statistics
            if 'signed_return' in labels.columns:
                returns = labels['signed_return']
                logger.info(f" Return stats: min={returns.min():.6f}, max={returns.max():.6f}, mean={returns.mean():.6f}")
            
            # Holding period statistics
            if 'holding_period' in labels.columns:
                holding = labels['holding_period']
                logger.info(f" Holding period stats: min={holding.min():.1f}min, max={holding.max():.1f}min, mean={holding.mean():.1f}min")
            
            # Show first few labels
            logger.info(f" First 3 labels:")
            logger.info(labels.head(3).to_string())
        
        return labels
        
    except Exception as e:
        logger.error(f" Failed to apply triple barrier: {e}")
        logger.error(traceback.format_exc())
        return None

def test_full_pipeline(labeler, data):
    """Test the complete labeling pipeline"""
    logger.info("\n=== TESTING FULL PIPELINE ===")
    
    try:
        # Use small subset for full pipeline test
        test_data = data.head(200).copy()
        logger.info(f" Testing full pipeline with {len(test_data)} records")
        
        labels = labeler.generate_labels(test_data)
        
        logger.info(f" Full pipeline completed successfully")
        logger.info(f" Final labels shape: {labels.shape}")
        
        if not labels.empty:
            logger.info(f" Final labels columns: {list(labels.columns)}")
            
            # Final statistics
            if 'label' in labels.columns:
                label_counts = labels['label'].value_counts().sort_index()
                logger.info(f" Final label distribution: {label_counts.to_dict()}")
        
        return labels
        
    except Exception as e:
        logger.error(f" Full pipeline failed: {e}")
        logger.error(traceback.format_exc())
        return None

def main():
    """Main diagnostic function"""
    logger.info(" Starting APEX-Lite Label Debugging...")
    logger.info(f" Timestamp: {datetime.now()}")
    
    # Test 1: Imports
    if not test_imports():
        logger.error(" Import test failed. Cannot continue.")
        return False
    
    # Test 2: Config loading
    config = test_config_loading()
    if config is None:
        logger.error(" Config loading failed. Cannot continue.")
        return False
    
    # Test 3: Data loading
    data = test_data_loading()
    if data is None:
        logger.error(" Data loading failed. Cannot continue.")
        return False
    
    # Test 4: ATR calculation
    atr = test_atr_calculation(data)
    if atr is None:
        logger.error(" ATR calculation failed. Cannot continue.")
        return False
    
    # Test 5: Labeler initialization
    labeler = test_labeler_initialization(config)
    if labeler is None:
        logger.error(" Labeler initialization failed. Cannot continue.")
        return False
    
    # Test 6: Barrier calculation
    barriers = test_barrier_calculation(labeler, data, atr)
    if barriers is None:
        logger.error(" Barrier calculation failed. Cannot continue.")
        return False
    
    # Test 7: Triple barrier application
    labels = test_triple_barrier_application(labeler, data, barriers)
    if labels is None:
        logger.error(" Triple barrier application failed. Cannot continue.")
        return False
    
    # Test 8: Full pipeline
    full_labels = test_full_pipeline(labeler, data)
    if full_labels is None:
        logger.error(" Full pipeline failed.")
        return False
    
    logger.info("\n ALL TESTS PASSED! The labeling system is working correctly.")
    logger.info("\n SUMMARY:")
    logger.info(f" Imports: OK")
    logger.info(f" Config loading: OK")
    logger.info(f" Data loading: OK ({data.shape})")
    logger.info(f" ATR calculation: OK")
    logger.info(f" Labeler initialization: OK")
    logger.info(f" Barrier calculation: OK ({barriers.shape})")
    logger.info(f" Triple barrier application: OK ({labels.shape})")
    logger.info(f" Full pipeline: OK ({full_labels.shape})")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if success:
            logger.info("\n DIAGNOSIS COMPLETE: No issues found in labeling system!")
            logger.info(" The problem might be in the chunking/parallel processing logic.")
        else:
            logger.error("\n DIAGNOSIS COMPLETE: Issues found in labeling system!")
            logger.error(" Check the logs above for specific error details.")
    except Exception as e:
        logger.error(f"\n CRITICAL ERROR in diagnosis script: {e}")
        logger.error(traceback.format_exc())
    
    logger.info(f"\n Detailed logs saved to: debug_labeling.log")