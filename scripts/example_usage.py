#!/usr/bin/env python3
"""
APEX-Lite Trading System - Example Usage

This script demonstrates various ways to use the APEX-Lite trading system,
including backtesting, paper trading, model training, and analysis.

Author: APEX-Lite Team
Date: 2024
"""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

from apex_lite import (
    TradingSystem,
    TradingSystemConfig,
    DataManager,
    FeaturePipeline,
    ModelTrainer,
    SimpleBacktest,
    PerformanceMetrics,
    RiskManager,
    PositionSizer,
    KillSwitch
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class APEXLiteExamples:
    """Collection of example use cases for APEX-Lite trading system."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize with configuration file."""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file {self.config_path} not found. Using defaults.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'system': {
                'mode': 'backtest',
                'symbols': ['BTCUSDT', 'ETHUSDT'],
                'timeframe': '1h',
                'initial_capital': 100000.0,
                'log_level': 'INFO'
            },
            'data': {
                'data_path': 'data',
                'lookback_days': 365
            },
            'models': {
                'model_path': 'models',
                'retrain_frequency': 'weekly'
            },
            'risk': {
                'max_position_size': 0.10,
                'max_daily_risk': 0.02,
                'max_drawdown': 0.15
            }
        }
    
    async def example_1_simple_backtest(self):
        """Example 1: Run a simple backtest on BTCUSDT."""
        logger.info("=== Example 1: Simple Backtest ===")
        
        # Create configuration for backtest
        config = TradingSystemConfig(
            mode="backtest",
            symbols=["BTCUSDT"],
            initial_capital=100000.0,
            data_path="data",
            model_path="models",
            backtest_start="2023-01-01",
            backtest_end="2024-01-01"
        )
        
        # Initialize trading system
        system = TradingSystem(config)
        await system.initialize()
        
        # Run backtest
        logger.info("Running backtest...")
        results = await system.run_backtest()
        
        # Display results
        self._display_backtest_results(results)
        
        await system.shutdown()
    
    async def example_2_multi_symbol_backtest(self):
        """Example 2: Multi-symbol backtest with custom parameters."""
        logger.info("=== Example 2: Multi-Symbol Backtest ===")
        
        config = TradingSystemConfig(
            mode="backtest",
            symbols=["BTCUSDT", "ETHUSDT", "ADAUSDT"],
            initial_capital=200000.0,
            data_path="data",
            model_path="models",
            backtest_start="2023-01-01",
            backtest_end="2024-01-01",
            max_position_size=0.15,  # 15% per position
            max_daily_risk=0.03,     # 3% daily risk
            commission=0.001,        # 0.1% commission
            slippage=0.0005         # 0.05% slippage
        )
        
        system = TradingSystem(config)
        await system.initialize()
        
        logger.info("Running multi-symbol backtest...")
        results = await system.run_backtest()
        
        self._display_backtest_results(results)
        self._analyze_symbol_performance(results)
        
        await system.shutdown()
    
    async def example_3_paper_trading(self):
        """Example 3: Start paper trading with real-time data."""
        logger.info("=== Example 3: Paper Trading ===")
        
        config = TradingSystemConfig(
            mode="paper",
            symbols=["BTCUSDT", "ETHUSDT"],
            initial_capital=50000.0,
            data_path="data",
            model_path="models",
            broker_name="simulated"
        )
        
        system = TradingSystem(config)
        await system.initialize()
        
        logger.info("Starting paper trading...")
        await system.start()
        
        # Run for a limited time (in real usage, this would run indefinitely)
        try:
            for i in range(10):  # Run for 10 iterations
                await asyncio.sleep(30)  # Wait 30 seconds between checks
                
                status = system.get_status()
                logger.info(f"Iteration {i+1}:")
                logger.info(f"  Portfolio Value: ${status['portfolio_value']:,.2f}")
                logger.info(f"  Open Positions: {status['open_positions']}")
                logger.info(f"  Daily PnL: ${status['daily_pnl']:,.2f}")
                
        except KeyboardInterrupt:
            logger.info("Stopping paper trading...")
        
        await system.stop()
    
    async def example_4_model_training(self):
        """Example 4: Train models on historical data."""
        logger.info("=== Example 4: Model Training ===")
        
        # Initialize data manager
        data_manager = DataManager(data_path="data")
        
        # Download data if needed
        symbols = ["BTCUSDT", "ETHUSDT"]
        for symbol in symbols:
            logger.info(f"Ensuring data for {symbol}...")
            await data_manager.ensure_data(
                symbol=symbol,
                timeframe="1h",
                lookback_days=730  # 2 years of data
            )
        
        # Initialize feature pipeline
        feature_pipeline = FeaturePipeline()
        
        # Initialize model trainer
        trainer = ModelTrainer(
            data_manager=data_manager,
            feature_pipeline=feature_pipeline,
            model_path="models"
        )
        
        # Train models for each symbol
        for symbol in symbols:
            logger.info(f"Training models for {symbol}...")
            
            # Load and prepare data
            data = await data_manager.get_data(symbol, "1h", lookback_days=730)
            
            # Train models
            report = await trainer.train_models(
                data=data,
                symbol=symbol,
                train_split=0.7,
                validation_split=0.2,
                test_split=0.1
            )
            
            # Display training results
            self._display_training_results(symbol, report)
    
    async def example_5_risk_analysis(self):
        """Example 5: Analyze risk management components."""
        logger.info("=== Example 5: Risk Analysis ===")
        
        # Initialize risk manager
        risk_manager = RiskManager(
            initial_capital=100000.0,
            max_position_size=0.10,
            max_daily_risk=0.02,
            max_drawdown=0.15
        )
        
        # Initialize position sizer
        position_sizer = PositionSizer(
            initial_capital=100000.0,
            default_method="fixed_risk",
            risk_per_trade=0.01
        )
        
        # Initialize kill switch
        kill_switch = KillSwitch()
        kill_switch.add_drawdown_trigger(threshold=0.10)
        kill_switch.add_daily_loss_trigger(threshold=0.03)
        kill_switch.add_consecutive_losses_trigger(threshold=5)
        
        # Simulate some trading scenarios
        logger.info("Simulating trading scenarios...")
        
        # Scenario 1: Normal trading
        logger.info("\nScenario 1: Normal Trading")
        portfolio_value = 100000.0
        
        for i in range(5):
            # Simulate position sizing
            confidence = 0.65 + (i * 0.05)  # Increasing confidence
            volatility = 0.02 - (i * 0.002)  # Decreasing volatility
            
            position_size = position_sizer.calculate_position_size(
                symbol="BTCUSDT",
                price=50000.0,
                confidence=confidence,
                volatility=volatility
            )
            
            logger.info(f"  Trade {i+1}: Confidence={confidence:.2f}, "
                       f"Volatility={volatility:.3f}, Size=${position_size:,.2f}")
            
            # Check if position can be opened
            can_open = risk_manager.can_open_position(
                symbol="BTCUSDT",
                position_size=position_size,
                current_price=50000.0
            )
            
            logger.info(f"    Can open position: {can_open}")
        
        # Scenario 2: High risk situation
        logger.info("\nScenario 2: High Risk Situation")
        
        # Simulate losses
        for i in range(3):
            loss = -2000 * (i + 1)  # Increasing losses
            risk_manager.record_trade_result("BTCUSDT", loss, 0.02)
            portfolio_value += loss
            
            # Update kill switch
            kill_switch.update_portfolio_state(
                portfolio_value=portfolio_value,
                daily_pnl=loss,
                drawdown=abs(loss) / 100000.0
            )
            
            logger.info(f"  Loss {i+1}: ${loss:,.2f}, "
                       f"Portfolio: ${portfolio_value:,.2f}")
            
            # Check kill switch status
            if kill_switch.is_triggered():
                logger.warning("  KILL SWITCH TRIGGERED!")
                events = kill_switch.get_recent_events(limit=1)
                if events:
                    logger.warning(f"  Reason: {events[0].trigger_type}")
                break
    
    async def example_6_custom_strategy(self):
        """Example 6: Implement a custom trading strategy."""
        logger.info("=== Example 6: Custom Strategy ===")
        
        # This example shows how to create a custom strategy
        # by extending the base components
        
        class CustomStrategy:
            def __init__(self, lookback_period: int = 20):
                self.lookback_period = lookback_period
                self.position = 0
                self.entry_price = 0
            
            def generate_signal(self, data: pd.DataFrame) -> Dict:
                """Simple moving average crossover strategy."""
                if len(data) < self.lookback_period:
                    return {'action': 'hold', 'confidence': 0.0}
                
                # Calculate moving averages
                short_ma = data['close'].rolling(5).mean().iloc[-1]
                long_ma = data['close'].rolling(self.lookback_period).mean().iloc[-1]
                current_price = data['close'].iloc[-1]
                
                # Generate signals
                if short_ma > long_ma and self.position <= 0:
                    confidence = min((short_ma - long_ma) / long_ma * 10, 1.0)
                    return {
                        'action': 'buy',
                        'confidence': confidence,
                        'price': current_price
                    }
                elif short_ma < long_ma and self.position >= 0:
                    confidence = min((long_ma - short_ma) / long_ma * 10, 1.0)
                    return {
                        'action': 'sell',
                        'confidence': confidence,
                        'price': current_price
                    }
                else:
                    return {'action': 'hold', 'confidence': 0.0}
        
        # Initialize custom strategy
        strategy = CustomStrategy(lookback_period=20)
        
        # Load some sample data
        data_manager = DataManager(data_path="data")
        
        try:
            # Ensure we have data
            await data_manager.ensure_data("BTCUSDT", "1h", lookback_days=30)
            data = await data_manager.get_data("BTCUSDT", "1h", lookback_days=30)
            
            logger.info(f"Testing custom strategy on {len(data)} data points")
            
            # Test strategy on historical data
            signals = []
            for i in range(25, len(data)):  # Start after lookback period
                window_data = data.iloc[i-25:i+1]
                signal = strategy.generate_signal(window_data)
                
                if signal['action'] != 'hold':
                    signals.append({
                        'timestamp': data.index[i],
                        'action': signal['action'],
                        'confidence': signal['confidence'],
                        'price': signal.get('price', data['close'].iloc[i])
                    })
            
            logger.info(f"Generated {len(signals)} signals:")
            for signal in signals[:10]:  # Show first 10 signals
                logger.info(f"  {signal['timestamp']}: {signal['action'].upper()} "
                           f"at ${signal['price']:.2f} (confidence: {signal['confidence']:.2f})")
            
            if len(signals) > 10:
                logger.info(f"  ... and {len(signals) - 10} more signals")
        
        except Exception as e:
            logger.error(f"Error in custom strategy example: {e}")
            logger.info("This example requires historical data. "
                       "Run with --mode research first to download data.")
    
    def _display_backtest_results(self, results: Dict):
        """Display backtest results in a formatted way."""
        logger.info("\n=== Backtest Results ===")
        logger.info(f"Total Return: {results.get('total_return', 0):.2%}")
        logger.info(f"Annualized Return: {results.get('annualized_return', 0):.2%}")
        logger.info(f"Sharpe Ratio: {results.get('sharpe_ratio', 0):.2f}")
        logger.info(f"Sortino Ratio: {results.get('sortino_ratio', 0):.2f}")
        logger.info(f"Maximum Drawdown: {results.get('max_drawdown', 0):.2%}")
        logger.info(f"Win Rate: {results.get('win_rate', 0):.2%}")
        logger.info(f"Profit Factor: {results.get('profit_factor', 0):.2f}")
        logger.info(f"Total Trades: {results.get('total_trades', 0)}")
        logger.info(f"Average Trade: ${results.get('avg_trade', 0):.2f}")
    
    def _analyze_symbol_performance(self, results: Dict):
        """Analyze performance by symbol."""
        if 'symbol_performance' in results:
            logger.info("\n=== Performance by Symbol ===")
            for symbol, perf in results['symbol_performance'].items():
                logger.info(f"{symbol}:")
                logger.info(f"  Return: {perf.get('return', 0):.2%}")
                logger.info(f"  Trades: {perf.get('trades', 0)}")
                logger.info(f"  Win Rate: {perf.get('win_rate', 0):.2%}")
    
    def _display_training_results(self, symbol: str, report: Dict):
        """Display model training results."""
        logger.info(f"\n=== Training Results for {symbol} ===")
        
        if 'data_stats' in report:
            stats = report['data_stats']
            logger.info(f"Training samples: {stats.get('train_samples', 0)}")
            logger.info(f"Validation samples: {stats.get('val_samples', 0)}")
            logger.info(f"Test samples: {stats.get('test_samples', 0)}")
        
        if 'model_performance' in report:
            perf = report['model_performance']
            logger.info(f"Validation F1 Score: {perf.get('val_f1', 0):.3f}")
            logger.info(f"Validation Accuracy: {perf.get('val_accuracy', 0):.3f}")
            logger.info(f"Test F1 Score: {perf.get('test_f1', 0):.3f}")
            logger.info(f"Test Accuracy: {perf.get('test_accuracy', 0):.3f}")
        
        if 'feature_importance' in report:
            importance = report['feature_importance']
            logger.info("Top 5 Features:")
            for i, (feature, score) in enumerate(importance[:5]):
                logger.info(f"  {i+1}. {feature}: {score:.3f}")


async def main():
    """Main function to run examples."""
    examples = APEXLiteExamples()
    
    print("APEX-Lite Trading System - Example Usage")
    print("========================================")
    print("Available examples:")
    print("1. Simple Backtest")
    print("2. Multi-Symbol Backtest")
    print("3. Paper Trading")
    print("4. Model Training")
    print("5. Risk Analysis")
    print("6. Custom Strategy")
    print("7. Run All Examples")
    
    try:
        choice = input("\nSelect example to run (1-7): ").strip()
        
        if choice == '1':
            await examples.example_1_simple_backtest()
        elif choice == '2':
            await examples.example_2_multi_symbol_backtest()
        elif choice == '3':
            await examples.example_3_paper_trading()
        elif choice == '4':
            await examples.example_4_model_training()
        elif choice == '5':
            await examples.example_5_risk_analysis()
        elif choice == '6':
            await examples.example_6_custom_strategy()
        elif choice == '7':
            logger.info("Running all examples...")
            await examples.example_1_simple_backtest()
            await examples.example_2_multi_symbol_backtest()
            await examples.example_4_model_training()
            await examples.example_5_risk_analysis()
            await examples.example_6_custom_strategy()
            # Skip paper trading in "run all" mode
        else:
            print("Invalid choice. Please select 1-7.")
    
    except KeyboardInterrupt:
        logger.info("\nExecution interrupted by user.")
    except Exception as e:
        logger.error(f"Error running example: {e}")
        logger.exception("Full traceback:")


if __name__ == "__main__":
    # Run the examples
    asyncio.run(main())