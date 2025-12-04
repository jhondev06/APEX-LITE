#!/usr/bin/env python3
"""Main entry point for APEX-Lite Trading System"""

import asyncio
import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.trading_system import TradingSystem, TradingSystemConfig, TradingMode
from apex_lite.utils import setup_logger, load_config


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="APEX-Lite Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode backtest --symbols BTCUSDT ETHUSDT --days 90
  python main.py --mode paper --symbols BTCUSDT --capital 50000
  python main.py --mode live --config config.yaml
  python main.py --mode research --symbols BTCUSDT --train-models
        """
    )
    
    # Mode selection
    parser.add_argument(
        '--mode', 
        choices=['backtest', 'paper', 'live', 'research'],
        default='paper',
        help='Trading mode (default: paper)'
    )
    
    # Symbol configuration
    parser.add_argument(
        '--symbols',
        nargs='+',
        default=['BTCUSDT'],
        help='Trading symbols (default: BTCUSDT)'
    )
    
    parser.add_argument(
        '--timeframe',
        default='1h',
        help='Data timeframe (default: 1h)'
    )
    
    # Capital and risk
    parser.add_argument(
        '--capital',
        type=float,
        default=100000.0,
        help='Initial capital (default: 100000)'
    )
    
    parser.add_argument(
        '--max-risk',
        type=float,
        default=0.02,
        help='Maximum daily risk (default: 0.02)'
    )
    
    parser.add_argument(
        '--position-size',
        type=float,
        default=0.1,
        help='Maximum position size (default: 0.1)'
    )
    
    # Data settings
    parser.add_argument(
        '--days',
        type=int,
        default=365,
        help='Lookback days for data (default: 365)'
    )
    
    parser.add_argument(
        '--data-path',
        default='data',
        help='Data directory path (default: data)'
    )
    
    # Model settings
    parser.add_argument(
        '--model-path',
        default='models',
        help='Model directory path (default: models)'
    )
    
    parser.add_argument(
        '--train-models',
        action='store_true',
        help='Force model retraining'
    )
    
    # Configuration file
    parser.add_argument(
        '--config',
        help='Configuration file path'
    )
    
    # Logging
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress console output'
    )
    
    return parser.parse_args()


def create_config_from_args(args) -> TradingSystemConfig:
    """Create trading system config from command line arguments
    
    Args:
        args: Parsed command line arguments
    
    Returns:
        TradingSystemConfig object
    """
    # Load base config from file if provided
    if args.config:
        base_config = load_config(args.config)
    else:
        base_config = {}
    
    # Override with command line arguments
    config = TradingSystemConfig(
        mode=TradingMode(args.mode),
        symbols=args.symbols,
        timeframe=args.timeframe,
        data_path=args.data_path,
        lookback_days=args.days,
        model_path=args.model_path,
        initial_capital=args.capital,
        max_daily_risk=args.max_risk,
        max_position_size=args.position_size,
        log_level=args.log_level
    )
    
    return config


async def run_trading_system(config: TradingSystemConfig, force_train: bool = False):
    """Run the trading system
    
    Args:
        config: Trading system configuration
        force_train: Force model retraining
    """
    logger = setup_logger("main")
    
    # Create trading system
    system = TradingSystem(config)
    
    try:
        # Initialize system
        logger.info(f"Starting APEX-Lite in {config.mode.value} mode")
        logger.info(f"Symbols: {', '.join(config.symbols)}")
        logger.info(f"Initial Capital: ${config.initial_capital:,.2f}")
        
        if not await system.initialize():
            logger.error("Failed to initialize trading system")
            return False
        
        # Force model training if requested
        if force_train and config.mode != TradingMode.BACKTEST:
            logger.info("Force training models...")
            await system._train_models()
        
        # Start system
        if not await system.start():
            logger.error("Failed to start trading system")
            return False
        
        # Handle different modes
        if config.mode == TradingMode.BACKTEST:
            # Backtest mode runs and exits
            logger.info("Backtest completed")
            
        elif config.mode == TradingMode.RESEARCH:
            # Research mode for analysis
            logger.info("Research mode - system initialized for analysis")
            
            # Display system status
            status = system.get_system_status()
            logger.info(f"System Status: {status}")
            
        else:
            # Live/Paper trading modes
            logger.info(f"{config.mode.value.title()} trading started")
            logger.info("Press Ctrl+C to stop the system")
            
            try:
                # Keep system running
                while system.status.value in ['running', 'starting']:
                    await asyncio.sleep(60)  # Check every minute
                    
                    # Display periodic status
                    if datetime.now().minute % 15 == 0:  # Every 15 minutes
                        status = system.get_system_status()
                        performance = system.get_performance_summary()
                        
                        logger.info("=== STATUS UPDATE ===")
                        logger.info(f"Status: {status['status']}")
                        logger.info(f"Uptime: {performance.get('uptime_hours', 0):.1f} hours")
                        logger.info(f"Portfolio Value: ${performance.get('total_equity', 0):,.2f}")
                        logger.info(f"Total PnL: ${performance.get('total_pnl', 0):,.2f} ({performance.get('total_pnl_pct', 0):.2%})")
                        logger.info(f"Active Positions: {performance.get('active_positions', 0)}")
                        logger.info(f"Max Drawdown: {performance.get('max_drawdown', 0):.2%}")
                        
            except KeyboardInterrupt:
                logger.info("Shutdown requested by user")
            
            except Exception as e:
                logger.error(f"System error: {e}")
            
            finally:
                # Stop system gracefully
                await system.stop()
                
                # Display final performance
                performance = system.get_performance_summary()
                logger.info("=== FINAL PERFORMANCE ===")
                logger.info(f"Total Runtime: {performance.get('uptime_hours', 0):.1f} hours")
                logger.info(f"Final Portfolio Value: ${performance.get('total_equity', 0):,.2f}")
                logger.info(f"Total PnL: ${performance.get('total_pnl', 0):,.2f} ({performance.get('total_pnl_pct', 0):.2%})")
                logger.info(f"Realized PnL: ${performance.get('realized_pnl', 0):,.2f}")
                logger.info(f"Unrealized PnL: ${performance.get('unrealized_pnl', 0):,.2f}")
                logger.info(f"Max Drawdown: {performance.get('max_drawdown', 0):.2%}")
        
        return True
        
    except Exception as e:
        logger.error(f"Trading system error: {e}")
        return False


def main():
    """Main entry point"""
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    logger = setup_logger(
        "main", 
        level=args.log_level,
        console=not args.quiet
    )
    
    # Create configuration
    config = create_config_from_args(args)
    
    # Display startup information
    logger.info("=== APEX-Lite Trading System ===")
    logger.info(f"Mode: {config.mode.value.upper()}")
    logger.info(f"Symbols: {', '.join(config.symbols)}")
    logger.info(f"Timeframe: {config.timeframe}")
    logger.info(f"Initial Capital: ${config.initial_capital:,.2f}")
    logger.info(f"Max Daily Risk: {config.max_daily_risk:.1%}")
    logger.info(f"Max Position Size: {config.max_position_size:.1%}")
    logger.info(f"Data Path: {config.data_path}")
    logger.info(f"Model Path: {config.model_path}")
    logger.info("=" * 40)
    
    try:
        # Run trading system
        success = asyncio.run(run_trading_system(config, args.train_models))
        
        if success:
            logger.info("APEX-Lite completed successfully")
            sys.exit(0)
        else:
            logger.error("APEX-Lite failed")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("APEX-Lite interrupted by user")
        sys.exit(0)
        
    except Exception as e:
        logger.error(f"APEX-Lite crashed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()