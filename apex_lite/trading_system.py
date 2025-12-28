"""Main trading system for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import threading
import time
import json
from pathlib import Path

from .utils import setup_logger, Config
from .ingest import BinanceVisionDownloader, DataProcessor
from .features import FeaturePipeline
from .models import ModelTrainer, SimpleEnsemble
from .backtest import SimpleBacktest, PerformanceMetrics
from .risk import RiskManager, PositionSizer, KillSwitch
from .execution import (
    OrderManager, PositionManager, BrokerInterface, SimulatedBroker,
    Order, OrderType, OrderSide, BrokerConfig, AccountType
)
from .execution.mt5_broker import MT5Broker


class TradingMode(Enum):
    """Trading system modes"""
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"
    RESEARCH = "research"


class SystemStatus(Enum):
    """System status"""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class TradingSystemConfig:
    """Trading system configuration"""
    # System settings
    mode: TradingMode = TradingMode.PAPER
    symbols: List[str] = field(default_factory=lambda: ["BTCUSDT"])
    timeframe: str = "1h"
    
    # Data settings
    data_path: str = "data"
    lookback_days: int = 365
    min_data_points: int = 1000
    
    # Model settings
    model_path: str = "models"
    retrain_frequency: str = "weekly"  # daily, weekly, monthly
    min_training_samples: int = 5000
    
    # Risk settings
    initial_capital: float = 100000.0
    max_daily_risk: float = 0.02  # 2%
    max_position_size: float = 0.1  # 10%
    max_total_exposure: float = 0.8  # 80%
    
    # Execution settings
    order_timeout: float = 30.0
    max_slippage: float = 0.005  # 0.5%
    
    # Monitoring settings
    heartbeat_interval: float = 30.0
    save_state_interval: float = 300.0  # 5 minutes
    
    # Logging
    log_level: str = "INFO"
    log_trades: bool = True
    log_signals: bool = True


class TradingSystem:
    """Main trading system orchestrator"""
    
    def __init__(self, config: TradingSystemConfig):
        self.config = config
        self.logger = setup_logger(f"{__name__}.TradingSystem")
        
        # System state
        self.status = SystemStatus.STOPPED
        self.start_time: Optional[datetime] = None
        self.last_heartbeat = datetime.now()
        
        # Core components
        self.data_downloader: Optional[BinanceVisionDownloader] = None
        self.data_processor: Optional[DataProcessor] = None
        self.feature_pipeline: Optional[FeaturePipeline] = None
        self.model_trainer: Optional[ModelTrainer] = None
        self.ensemble: Optional[SimpleEnsemble] = None
        
        # Risk and execution
        self.risk_manager: Optional[RiskManager] = None
        self.position_sizer: Optional[PositionSizer] = None
        self.kill_switch: Optional[KillSwitch] = None
        self.order_manager: Optional[OrderManager] = None
        self.position_manager: Optional[PositionManager] = None
        self.broker: Optional[BrokerInterface] = None
        
        # Backtesting
        self.backtest: Optional[SimpleBacktest] = None
        self.performance_metrics: Optional[PerformanceMetrics] = None
        
        # Data storage
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.current_prices: Dict[str, float] = {}
        self.signals: Dict[str, Dict[str, Any]] = {}
        
        # Threading
        self.main_loop_thread: Optional[threading.Thread] = None
        self.data_update_thread: Optional[threading.Thread] = None
        self.shutdown_event = threading.Event()
        
        # State persistence
        self.state_file = Path(config.data_path) / "system_state.json"
        
        self.logger.info(f"Trading system initialized in {config.mode.value} mode")
    
    async def initialize(self) -> bool:
        """Initialize all system components
        
        Returns:
            True if initialization successful
        """
        try:
            self.status = SystemStatus.STARTING
            self.logger.info("Initializing trading system...")
            
            # Create directories
            Path(self.config.data_path).mkdir(parents=True, exist_ok=True)
            Path(self.config.model_path).mkdir(parents=True, exist_ok=True)
            
            # Initialize data components
            await self._initialize_data_components()
            
            # Initialize models
            await self._initialize_models()
            
            # Initialize risk management
            await self._initialize_risk_management()
            
            # Initialize execution (if not backtest)
            if self.config.mode != TradingMode.BACKTEST:
                await self._initialize_execution()
            
            # Initialize backtesting (if needed)
            if self.config.mode in [TradingMode.BACKTEST, TradingMode.RESEARCH]:
                await self._initialize_backtesting()
            
            # Load historical state
            self._load_system_state()
            
            self.logger.info("Trading system initialization complete")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize trading system: {e}")
            self.status = SystemStatus.ERROR
            return False
    
    async def _initialize_data_components(self):
        """Initialize data download and processing components"""
        # Data downloader
        self.data_downloader = BinanceVisionDownloader(
            data_dir=self.config.data_path
        )
        
        # Data processor
        processor_config = Config()
        processor_config.data = type('DataConfig', (), {
            'min_data_points': self.config.min_data_points,
            'outlier_threshold': 3.0,
            'fill_method': 'forward'
        })()
        
        self.data_processor = DataProcessor(processor_config)
        
        self.logger.info("Data components initialized")
    
    async def _initialize_models(self):
        """Initialize feature pipeline and models"""
        # Feature pipeline
        feature_config = Config()
        feature_config.features = type('FeatureConfig', (), {
            'lookback_periods': [5, 10, 20, 50],
            'volatility_windows': [10, 20, 50],
            'enable_microstructure': True,
            'enable_regime_detection': True
        })()
        
        self.feature_pipeline = FeaturePipeline(feature_config)
        
        # Model trainer
        model_config = Config()
        model_config.models = type('ModelConfig', (), {
            'validation_split': 0.2,
            'min_samples_per_class': 100,
            'max_features': 50
        })()
        
        self.model_trainer = ModelTrainer(model_config)
        
        # Try to load existing ensemble
        ensemble_path = Path(self.config.model_path) / "ensemble.pkl"
        if ensemble_path.exists():
            try:
                self.ensemble = SimpleEnsemble.load(str(ensemble_path))
                self.logger.info("Loaded existing ensemble model")
            except Exception as e:
                self.logger.warning(f"Failed to load ensemble: {e}")
        
        self.logger.info("Model components initialized")
    
    async def _initialize_risk_management(self):
        """Initialize risk management components"""
        # Risk manager
        risk_config = Config()
        risk_config.risk = type('RiskConfig', (), {
            'max_daily_risk': self.config.max_daily_risk,
            'max_position_size': self.config.max_position_size,
            'max_total_exposure': self.config.max_total_exposure,
            'max_consecutive_losses': 5,
            'max_daily_drawdown': 0.05,
            'max_positions': 10,
            'max_daily_trades': 50
        })()
        
        self.risk_manager = RiskManager(risk_config)
        
        # Position sizer
        sizer_config = Config()
        sizer_config.position_sizing = type('SizerConfig', (), {
            'default_method': 'fixed_risk',
            'risk_per_trade': 0.01,
            'max_position_size': self.config.max_position_size,
            'volatility_lookback': 20,
            'confidence_scaling': True
        })()
        
        self.position_sizer = PositionSizer(sizer_config)
        
        # Kill switch
        kill_switch_config = Config()
        kill_switch_config.kill_switch = type('KillSwitchConfig', (), {
            'max_drawdown': 0.1,
            'max_daily_loss': self.config.max_daily_risk * 2,
            'max_consecutive_losses': 10,
            'volatility_threshold': 0.05,
            'enable_monitoring': True
        })()
        
        self.kill_switch = KillSwitch(kill_switch_config)
        
        # Register kill switch callbacks
        self.kill_switch.register_callback('emergency_stop', self._emergency_stop_callback)
        
        self.logger.info("Risk management components initialized")
    
    async def _initialize_execution(self):
        """Initialize execution components"""
        # Broker configuration
        broker_config = BrokerConfig(
            broker_name="simulated" if self.config.mode == TradingMode.PAPER else "live",
            sandbox=self.config.mode == TradingMode.PAPER,
            account_type=AccountType.MARGIN,
            max_orders_per_second=5.0,
            execution_timeout=self.config.order_timeout,
            default_slippage=self.config.max_slippage
        )
        
        # Initialize broker
        if self.config.mode == TradingMode.PAPER:
            self.broker = SimulatedBroker(broker_config, self.config.initial_capital)
        elif self.config.mode == "mt5":
            # Load MT5 config
            mt5_config = Config() # Assuming global config is accessible or passed
            # In a real scenario, we'd access the full config object. 
            # For now, we'll assume config.yaml values are available via a helper or passed in config
            # But self.config here is TradingSystemConfig dataclass, not the full yaml.
            # We need to extend TradingSystemConfig or load yaml here.
            
            # Let's assume we can pass the MT5 specific config via BrokerConfig or similar
            # For this refactor, we will instantiate MT5Broker with placeholders that should be filled from config.yaml
            # Ideally, TradingSystemConfig should have an 'mt5_config' field.
            
            # Updating BrokerConfig to hold MT5 credentials temporarily or use a dict
            broker_config.account_id = "0" # Placeholder
            broker_config.broker_name = "mt5"
            
            self.broker = MT5Broker(broker_config)
            self.logger.info("Initialized MT5 Broker")
        else:
            # Would initialize real broker here
            self.broker = SimulatedBroker(broker_config, self.config.initial_capital)
            self.logger.warning("Live trading not implemented, using simulated broker")
        
        # Connect to broker
        if not await self.broker.connect():
            raise RuntimeError("Failed to connect to broker")
        
        # Order manager
        order_config = Config()
        order_config.execution = type('ExecutionConfig', (), {
            'order_timeout': self.config.order_timeout,
            'max_retries': 3,
            'retry_delay': 1.0
        })()
        
        self.order_manager = OrderManager(order_config, self.broker)
        
        # Position manager
        position_config = Config()
        position_config.risk = type('RiskConfig', (), {
            'max_position_size': self.config.max_position_size,
            'max_total_exposure': self.config.max_total_exposure
        })()
        position_config.execution = type('ExecutionConfig', (), {
            'margin_requirement': 0.1
        })()
        
        self.position_manager = PositionManager(position_config)
        
        # Register callbacks
        self.order_manager.register_callback('order_filled', self._on_order_filled)
        self.position_manager.register_callback('position_opened', self._on_position_opened)
        self.position_manager.register_callback('position_closed', self._on_position_closed)
        
        self.logger.info("Execution components initialized")
    
    async def _initialize_backtesting(self):
        """Initialize backtesting components"""
        backtest_config = Config()
        backtest_config.backtest = type('BacktestConfig', (), {
            'initial_capital': self.config.initial_capital,
            'commission': 0.001,
            'slippage': 0.0005,
            'position_size': 0.1,
            'stop_loss': 0.02,
            'take_profit': 0.04
        })()
        
        self.backtest = SimpleBacktest(backtest_config)
        self.performance_metrics = PerformanceMetrics()
        
        self.logger.info("Backtesting components initialized")
    
    async def start(self) -> bool:
        """Start the trading system
        
        Returns:
            True if started successfully
        """
        if self.status != SystemStatus.STOPPED:
            self.logger.warning(f"Cannot start system in {self.status.value} state")
            return False
        
        try:
            # Initialize if not done
            if not await self.initialize():
                return False
            
            self.status = SystemStatus.RUNNING
            self.start_time = datetime.now()
            
            # Start main trading loop
            if self.config.mode == TradingMode.BACKTEST:
                await self._run_backtest()
            else:
                self._start_trading_loop()
            
            self.logger.info(f"Trading system started in {self.config.mode.value} mode")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start trading system: {e}")
            self.status = SystemStatus.ERROR
            return False
    
    def _start_trading_loop(self):
        """Start the main trading loop in a separate thread"""
        def trading_loop():
            asyncio.run(self._main_trading_loop())
        
        self.main_loop_thread = threading.Thread(target=trading_loop, daemon=True)
        self.main_loop_thread.start()
        
        # Start data update thread
        self.data_update_thread = threading.Thread(target=self._data_update_loop, daemon=True)
        self.data_update_thread.start()
    
    async def _main_trading_loop(self):
        """Main trading loop for live/paper trading"""
        self.logger.info("Starting main trading loop")
        
        last_signal_time = {}
        last_state_save = datetime.now()
        
        while not self.shutdown_event.is_set() and self.status == SystemStatus.RUNNING:
            try:
                current_time = datetime.now()
                
                # Update heartbeat
                self.last_heartbeat = current_time
                
                # Check kill switch
                if self.kill_switch and self.kill_switch.is_triggered():
                    self.logger.error("Kill switch triggered, stopping system")
                    await self.emergency_stop()
                    break
                
                # Process each symbol
                for symbol in self.config.symbols:
                    try:
                        # Check if we have recent data
                        if symbol not in self.market_data:
                            continue
                        
                        # Check if enough time has passed since last signal
                        last_time = last_signal_time.get(symbol, datetime.min)
                        if (current_time - last_time).total_seconds() < 300:  # 5 minutes
                            continue
                        
                        # Generate signal
                        signal = await self._generate_signal(symbol)
                        if signal:
                            await self._process_signal(symbol, signal)
                            last_signal_time[symbol] = current_time
                    
                    except Exception as e:
                        self.logger.error(f"Error processing {symbol}: {e}")
                
                # Update risk management
                if self.risk_manager:
                    portfolio_metrics = self.position_manager.get_portfolio_metrics()
                    self.risk_manager.update_portfolio_state(
                        total_value=portfolio_metrics['total_equity'],
                        daily_pnl=portfolio_metrics['daily_pnl'],
                        positions=len(self.position_manager.get_all_positions())
                    )
                
                # Save state periodically
                if (current_time - last_state_save).total_seconds() > self.config.save_state_interval:
                    self._save_system_state()
                    last_state_save = current_time
                
                # Sleep before next iteration
                await asyncio.sleep(10)  # 10 second loop
                
            except Exception as e:
                self.logger.error(f"Error in main trading loop: {e}")
                await asyncio.sleep(30)  # Longer sleep on error
        
        self.logger.info("Main trading loop stopped")
    
    def _data_update_loop(self):
        """Data update loop for live data"""
        self.logger.info("Starting data update loop")
        
        while not self.shutdown_event.is_set() and self.status == SystemStatus.RUNNING:
            try:
                # Update market data for each symbol
                for symbol in self.config.symbols:
                    if self.broker:
                        # Get current market data
                        market_data = asyncio.run(self.broker.get_market_data(symbol))
                        if market_data:
                            self.current_prices[symbol] = market_data.last
                            
                            # Update position manager with current prices
                            self.position_manager.update_market_prices({symbol: market_data.last})
                
                time.sleep(5)  # Update every 5 seconds
                
            except Exception as e:
                self.logger.error(f"Error in data update loop: {e}")
                time.sleep(30)
        
        self.logger.info("Data update loop stopped")
    
    async def _generate_signal(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Generate trading signal for symbol
        
        Args:
            symbol: Trading symbol
        
        Returns:
            Signal dictionary or None
        """
        if not self.ensemble or symbol not in self.market_data:
            return None
        
        try:
            # Get recent data
            data = self.market_data[symbol].tail(1000)  # Last 1000 bars
            
            if len(data) < 100:
                return None
            
            # Generate features
            features = self.feature_pipeline.transform(data)
            if features is None or len(features) == 0:
                return None
            
            # Get latest features
            latest_features = features.iloc[-1:]
            
            # Make prediction
            prediction = self.ensemble.predict(latest_features)
            confidence = self.ensemble.predict_proba(latest_features)
            
            if len(prediction) == 0:
                return None
            
            signal_value = prediction[0]
            signal_confidence = confidence[0].max() if len(confidence) > 0 else 0.5
            
            # Only generate signal if confidence is high enough
            if signal_confidence < 0.6:
                return None
            
            # Create signal
            signal = {
                'symbol': symbol,
                'timestamp': datetime.now(),
                'signal': signal_value,
                'confidence': signal_confidence,
                'current_price': self.current_prices.get(symbol, 0),
                'features': latest_features.to_dict('records')[0] if len(latest_features) > 0 else {}
            }
            
            if self.config.log_signals:
                self.logger.info(f"Signal generated: {symbol} {signal_value} (conf: {signal_confidence:.3f})")
            
            return signal
            
        except Exception as e:
            self.logger.error(f"Error generating signal for {symbol}: {e}")
            return None
    
    async def _process_signal(self, symbol: str, signal: Dict[str, Any]):
        """Process trading signal
        
        Args:
            symbol: Trading symbol
            signal: Signal dictionary
        """
        try:
            signal_value = signal['signal']
            confidence = signal['confidence']
            current_price = signal['current_price']
            
            if current_price <= 0:
                return
            
            # Check if we can open position
            current_position = self.position_manager.get_position(symbol)
            
            # Determine action
            if signal_value == 1 and (not current_position or current_position.is_flat):
                # Buy signal
                await self._execute_buy_signal(symbol, current_price, confidence)
            
            elif signal_value == -1 and (not current_position or current_position.is_flat):
                # Sell signal
                await self._execute_sell_signal(symbol, current_price, confidence)
            
            elif signal_value == 0 and current_position and not current_position.is_flat:
                # Exit signal
                await self._execute_exit_signal(symbol, current_position)
            
            # Store signal
            self.signals[symbol] = signal
            
        except Exception as e:
            self.logger.error(f"Error processing signal for {symbol}: {e}")
    
    async def _execute_buy_signal(self, symbol: str, price: float, confidence: float):
        """Execute buy signal
        
        Args:
            symbol: Trading symbol
            price: Current price
            confidence: Signal confidence
        """
        # Check risk management
        if not self.risk_manager.can_open_position(symbol, 'long'):
            self.logger.info(f"Risk manager blocked buy signal for {symbol}")
            return
        
        # Calculate position size
        portfolio_value = self.position_manager.get_portfolio_metrics()['total_equity']
        
        position_size = self.position_sizer.calculate_position_size(
            symbol=symbol,
            price=price,
            portfolio_value=portfolio_value,
            confidence=confidence,
            volatility=0.02  # Would calculate from data
        )
        
        if position_size <= 0:
            return
        
        # Check position manager
        can_open, reason = self.position_manager.can_open_position(symbol, position_size, price)
        if not can_open:
            self.logger.info(f"Position manager blocked buy signal for {symbol}: {reason}")
            return
        
        # Create and submit order
        order = Order(
            symbol=symbol,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=position_size,
            metadata={'signal_confidence': confidence, 'signal_type': 'buy'}
        )
        
        success = await self.order_manager.submit_order(order)
        if success:
            self.logger.info(f"Buy order submitted: {symbol} {position_size:.4f} @ market")
        else:
            self.logger.error(f"Failed to submit buy order for {symbol}")
    
    async def _execute_sell_signal(self, symbol: str, price: float, confidence: float):
        """Execute sell signal
        
        Args:
            symbol: Trading symbol
            price: Current price
            confidence: Signal confidence
        """
        # Check risk management
        if not self.risk_manager.can_open_position(symbol, 'short'):
            self.logger.info(f"Risk manager blocked sell signal for {symbol}")
            return
        
        # Calculate position size
        portfolio_value = self.position_manager.get_portfolio_metrics()['total_equity']
        
        position_size = self.position_sizer.calculate_position_size(
            symbol=symbol,
            price=price,
            portfolio_value=portfolio_value,
            confidence=confidence,
            volatility=0.02  # Would calculate from data
        )
        
        if position_size <= 0:
            return
        
        # Check position manager
        can_open, reason = self.position_manager.can_open_position(symbol, -position_size, price)
        if not can_open:
            self.logger.info(f"Position manager blocked sell signal for {symbol}: {reason}")
            return
        
        # Create and submit order
        order = Order(
            symbol=symbol,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=position_size,
            metadata={'signal_confidence': confidence, 'signal_type': 'sell'}
        )
        
        success = await self.order_manager.submit_order(order)
        if success:
            self.logger.info(f"Sell order submitted: {symbol} {position_size:.4f} @ market")
        else:
            self.logger.error(f"Failed to submit sell order for {symbol}")
    
    async def _execute_exit_signal(self, symbol: str, position):
        """Execute exit signal
        
        Args:
            symbol: Trading symbol
            position: Current position
        """
        # Close position
        success = self.position_manager.close_position(symbol, "Exit signal")
        if success:
            # Create closing order
            side = OrderSide.SELL if position.is_long else OrderSide.BUY
            
            order = Order(
                symbol=symbol,
                side=side,
                order_type=OrderType.MARKET,
                quantity=abs(position.quantity),
                metadata={'signal_type': 'exit'}
            )
            
            success = await self.order_manager.submit_order(order)
            if success:
                self.logger.info(f"Exit order submitted: {symbol}")
            else:
                self.logger.error(f"Failed to submit exit order for {symbol}")
    
    async def _run_backtest(self):
        """Run backtest mode"""
        self.logger.info("Starting backtest")
        
        try:
            # Load historical data
            await self._load_historical_data()
            
            # Train models if needed
            if not self.ensemble:
                await self._train_models()
            
            # Run backtest for each symbol
            all_results = {}
            
            for symbol in self.config.symbols:
                if symbol not in self.market_data:
                    continue
                
                self.logger.info(f"Running backtest for {symbol}")
                
                # Generate signals for entire dataset
                data = self.market_data[symbol]
                features = self.feature_pipeline.transform(data)
                
                if features is None or len(features) == 0:
                    continue
                
                predictions = self.ensemble.predict(features)
                confidences = self.ensemble.predict_proba(features)
                
                # Create signals DataFrame
                signals_df = pd.DataFrame({
                    'timestamp': features.index,
                    'signal': predictions,
                    'confidence': [conf.max() for conf in confidences]
                })
                
                # Run backtest
                results = self.backtest.run(
                    data=data,
                    signals=signals_df,
                    symbol=symbol
                )
                
                all_results[symbol] = results
            
            # Calculate performance metrics
            self._calculate_backtest_performance(all_results)
            
            self.status = SystemStatus.STOPPED
            self.logger.info("Backtest completed")
            
        except Exception as e:
            self.logger.error(f"Backtest failed: {e}")
            self.status = SystemStatus.ERROR
    
    async def _load_historical_data(self):
        """Load historical data for backtesting"""
        self.logger.info("Loading historical data")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.config.lookback_days)
        
        for symbol in self.config.symbols:
            try:
                # Download data
                await self.data_downloader.download_klines(
                    symbol=symbol,
                    interval=self.config.timeframe,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d')
                )
                
                # Load and process data
                data_file = Path(self.config.data_path) / f"{symbol}_{self.config.timeframe}.parquet"
                if data_file.exists():
                    data = pd.read_parquet(data_file)
                    processed_data = self.data_processor.process_single_symbol(data, symbol)
                    
                    if len(processed_data) >= self.config.min_data_points:
                        self.market_data[symbol] = processed_data
                        self.logger.info(f"Loaded {len(processed_data)} data points for {symbol}")
                    else:
                        self.logger.warning(f"Insufficient data for {symbol}: {len(processed_data)} points")
                
            except Exception as e:
                self.logger.error(f"Failed to load data for {symbol}: {e}")
    
    async def _train_models(self):
        """Train models on historical data"""
        self.logger.info("Training models")
        
        try:
            # Combine data from all symbols
            all_data = []
            for symbol, data in self.market_data.items():
                data_copy = data.copy()
                data_copy['symbol'] = symbol
                all_data.append(data_copy)
            
            if not all_data:
                raise ValueError("No data available for training")
            
            combined_data = pd.concat(all_data, ignore_index=True)
            
            # Train models
            self.ensemble = self.model_trainer.train(
                data=combined_data,
                save_path=self.config.model_path
            )
            
            self.logger.info("Model training completed")
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            raise
    
    def _calculate_backtest_performance(self, results: Dict[str, Any]):
        """Calculate and display backtest performance
        
        Args:
            results: Backtest results by symbol
        """
        self.logger.info("Calculating backtest performance")
        
        # Combine results from all symbols
        all_trades = []
        all_equity_curves = []
        
        for symbol, result in results.items():
            trades = result.get('trades', [])
            equity_curve = result.get('equity_curve', pd.DataFrame())
            
            all_trades.extend(trades)
            if not equity_curve.empty:
                all_equity_curves.append(equity_curve)
        
        if all_trades and all_equity_curves:
            # Combine equity curves
            combined_equity = pd.concat(all_equity_curves).groupby('timestamp')['portfolio_value'].last()
            
            # Calculate metrics
            metrics = self.performance_metrics.calculate_metrics(
                trades=all_trades,
                equity_curve=combined_equity
            )
            
            # Display results
            self.logger.info("=== BACKTEST RESULTS ===")
            self.logger.info(f"Total Trades: {metrics['total_trades']}")
            self.logger.info(f"Win Rate: {metrics['win_rate']:.2%}")
            self.logger.info(f"Total Return: {metrics['total_return']:.2%}")
            self.logger.info(f"Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
            self.logger.info(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
            self.logger.info(f"Profit Factor: {metrics['profit_factor']:.3f}")
            
            # Save results
            results_file = Path(self.config.data_path) / "backtest_results.json"
            with open(results_file, 'w') as f:
                # Convert numpy types to native Python types for JSON serialization
                json_metrics = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                              for k, v in metrics.items()}
                json.dump(json_metrics, f, indent=2, default=str)
    
    async def stop(self):
        """Stop the trading system"""
        self.logger.info("Stopping trading system")
        
        self.status = SystemStatus.STOPPED
        self.shutdown_event.set()
        
        # Close all positions if in live/paper mode
        if self.position_manager and self.config.mode != TradingMode.BACKTEST:
            self.position_manager.close_all_positions("System shutdown")
        
        # Disconnect from broker
        if self.broker:
            await self.broker.disconnect()
        
        # Wait for threads to finish
        if self.main_loop_thread and self.main_loop_thread.is_alive():
            self.main_loop_thread.join(timeout=10)
        
        if self.data_update_thread and self.data_update_thread.is_alive():
            self.data_update_thread.join(timeout=5)
        
        # Save final state
        self._save_system_state()
        
        self.logger.info("Trading system stopped")
    
    async def emergency_stop(self):
        """Emergency stop the trading system"""
        self.logger.error("EMERGENCY STOP ACTIVATED")
        
        self.status = SystemStatus.EMERGENCY_STOP
        
        # Immediately close all positions
        if self.position_manager:
            self.position_manager.close_all_positions("Emergency stop")
        
        # Cancel all pending orders
        if self.order_manager:
            await self.order_manager.cancel_all_orders()
        
        # Stop system
        await self.stop()
    
    def _emergency_stop_callback(self, event):
        """Callback for kill switch emergency stop
        
        Args:
            event: Kill switch event
        """
        self.logger.error(f"Kill switch triggered: {event.trigger_type.value} - {event.message}")
        asyncio.create_task(self.emergency_stop())
    
    def _on_order_filled(self, order: Order):
        """Callback for order fills
        
        Args:
            order: Filled order
        """
        if self.config.log_trades:
            total_filled = sum(fill.quantity for fill in order.fills)
            avg_price = sum(fill.price * fill.quantity for fill in order.fills) / total_filled if total_filled > 0 else 0
            
            self.logger.info(f"Order filled: {order.symbol} {order.side.value} {total_filled:.4f} @ {avg_price:.6f}")
        
        # Update position manager
        for fill in order.fills:
            self.position_manager.update_position_from_fill(order, fill.price, fill.quantity, fill.commission)
        
        # Update risk manager
        if self.risk_manager:
            pnl = 0  # Would calculate actual PnL
            self.risk_manager.record_trade_result(order.symbol, pnl, order.side.value)
    
    def _on_position_opened(self, position):
        """Callback for position opened
        
        Args:
            position: Opened position
        """
        self.logger.info(f"Position opened: {position.symbol} {position.side.value} {abs(position.quantity):.4f}")
    
    def _on_position_closed(self, position):
        """Callback for position closed
        
        Args:
            position: Closed position
        """
        self.logger.info(f"Position closed: {position.symbol} PnL: ${position.realized_pnl:.2f}")
        
        # Update position sizer with result
        if self.position_sizer:
            self.position_sizer.update_result(
                symbol=position.symbol,
                pnl=position.realized_pnl,
                duration_hours=position.duration_hours
            )
    
    def _save_system_state(self):
        """Save system state to file"""
        try:
            state = {
                'status': self.status.value,
                'start_time': self.start_time.isoformat() if self.start_time else None,
                'last_heartbeat': self.last_heartbeat.isoformat(),
                'current_prices': self.current_prices,
                'signals': {k: {**v, 'timestamp': v['timestamp'].isoformat()} 
                           for k, v in self.signals.items()}
            }
            
            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Failed to save system state: {e}")
    
    def _load_system_state(self):
        """Load system state from file"""
        try:
            if self.state_file.exists():
                with open(self.state_file, 'r') as f:
                    state = json.load(f)
                
                self.current_prices = state.get('current_prices', {})
                
                # Load signals
                signals = state.get('signals', {})
                for symbol, signal in signals.items():
                    signal['timestamp'] = datetime.fromisoformat(signal['timestamp'])
                    self.signals[symbol] = signal
                
                self.logger.info("System state loaded")
                
        except Exception as e:
            self.logger.error(f"Failed to load system state: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status
        
        Returns:
            System status dictionary
        """
        status = {
            'status': self.status.value,
            'mode': self.config.mode.value,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'uptime_seconds': (datetime.now() - self.start_time).total_seconds() if self.start_time else 0,
            'last_heartbeat': self.last_heartbeat.isoformat(),
            'symbols': self.config.symbols,
            'current_prices': self.current_prices
        }
        
        # Add component status
        if self.broker:
            status['broker'] = self.broker.get_connection_stats()
        
        if self.position_manager:
            status['portfolio'] = self.position_manager.get_portfolio_metrics()
            status['positions'] = len(self.position_manager.get_all_positions())
        
        if self.risk_manager:
            status['risk'] = {
                'can_trade': self.risk_manager.can_open_position('ANY', 'long'),
                'daily_pnl': self.risk_manager.daily_pnl,
                'consecutive_losses': self.risk_manager.consecutive_losses
            }
        
        if self.kill_switch:
            status['kill_switch'] = {
                'is_triggered': self.kill_switch.is_triggered(),
                'active_triggers': len([t for t in self.kill_switch.triggers.values() if t.is_active])
            }
        
        return status
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary
        
        Returns:
            Performance summary dictionary
        """
        summary = {
            'mode': self.config.mode.value,
            'symbols': self.config.symbols,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'uptime_hours': (datetime.now() - self.start_time).total_seconds() / 3600 if self.start_time else 0
        }
        
        if self.position_manager:
            portfolio_metrics = self.position_manager.get_portfolio_metrics()
            summary.update({
                'total_equity': portfolio_metrics['total_equity'],
                'total_pnl': portfolio_metrics['total_pnl'],
                'total_pnl_pct': portfolio_metrics['total_pnl_pct'],
                'realized_pnl': portfolio_metrics['realized_pnl'],
                'unrealized_pnl': portfolio_metrics['unrealized_pnl'],
                'max_drawdown': portfolio_metrics['max_drawdown'],
                'active_positions': portfolio_metrics['active_positions']
            })
        
        return summary