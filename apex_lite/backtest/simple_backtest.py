"""Simple event-driven backtest for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from ..utils import setup_logger, Config
from ..models import ModelTrainer
from .performance_metrics import PerformanceMetrics


@dataclass
class Trade:
    """Represents a single trade"""
    entry_time: datetime
    exit_time: Optional[datetime]
    symbol: str
    side: int  # 1 for long, -1 for short
    entry_price: float
    exit_price: Optional[float]
    size: float
    pnl: Optional[float]
    commission: float
    slippage: float
    signal_confidence: float
    expert_info: Dict[str, Any]
    exit_reason: Optional[str]  # 'profit_target', 'stop_loss', 'time_exit', 'signal_exit'
    
    @property
    def is_open(self) -> bool:
        return self.exit_time is None
    
    @property
    def duration_hours(self) -> Optional[float]:
        if self.exit_time is None:
            return None
        return (self.exit_time - self.entry_time).total_seconds() / 3600
    
    def close_trade(self, exit_time: datetime, exit_price: float, exit_reason: str):
        """Close the trade"""
        self.exit_time = exit_time
        self.exit_price = exit_price
        self.exit_reason = exit_reason
        
        # Calculate PnL
        price_change = (exit_price - self.entry_price) / self.entry_price
        gross_pnl = self.side * price_change * self.size
        self.pnl = gross_pnl - self.commission - self.slippage


class SimpleBacktest:
    """Simple event-driven backtest engine"""
    
    def __init__(self, config: Config, model_trainer: ModelTrainer):
        self.config = config
        self.model_trainer = model_trainer
        self.logger = setup_logger(f"{__name__}.SimpleBacktest")
        
        # Backtest state
        self.trades: List[Trade] = []
        self.open_trades: Dict[str, Trade] = {}  # symbol -> trade
        self.portfolio_value = 100000.0  # Starting capital
        self.cash = self.portfolio_value
        self.positions: Dict[str, float] = {}  # symbol -> position size
        
        # Performance tracking
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.daily_returns: List[float] = []
        self.performance_metrics = None
        
        # Risk management state
        self.daily_pnl = 0.0
        self.consecutive_losses = 0
        self.last_trade_date = None
        self.daily_trade_count = 0
        
        # Configuration
        self.max_position_size = config.risk.max_position_size
        self.max_daily_risk = config.risk.max_daily_risk
        self.max_consecutive_losses = config.risk.max_consecutive_losses
        self.daily_drawdown_limit = config.risk.daily_drawdown_limit
        self.maker_fee = config.costs.maker_fee
        self.taker_fee = config.costs.taker_fee
        self.slippage = config.costs.slippage
    
    def run_backtest(self, data: pd.DataFrame, 
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None) -> Dict[str, Any]:
        """Run the complete backtest
        
        Args:
            data: OHLCV data for backtesting
            start_date: Start date for backtest (YYYY-MM-DD)
            end_date: End date for backtest (YYYY-MM-DD)
        
        Returns:
            Backtest results dictionary
        """
        self.logger.info("Starting backtest")
        
        # Filter data by date range
        if start_date or end_date:
            data = self._filter_data_by_date(data, start_date, end_date)
        
        if len(data) == 0:
            raise ValueError("No data available for backtesting")
        
        self.logger.info(f"Backtesting on {len(data)} data points from {data.index[0]} to {data.index[-1]}")
        
        # Reset state
        self._reset_backtest_state()
        
        # Generate predictions for the entire period
        self.logger.info("Generating predictions...")
        predictions, confidence, expert_info = self.model_trainer.predict(data)
        
        # Create prediction DataFrame
        pred_df = pd.DataFrame({
            'prediction': predictions,
            'confidence': confidence
        }, index=data.index[:len(predictions)])
        
        # Add expert info
        for key, values in expert_info.items():
            if isinstance(values, np.ndarray) and len(values) == len(predictions):
                pred_df[key] = values
        
        # Run event loop
        self.logger.info("Running backtest simulation...")
        self._run_event_loop(data, pred_df)
        
        # Calculate final performance metrics
        self.performance_metrics = PerformanceMetrics(self.trades, self.equity_curve)
        results = self.performance_metrics.calculate_all_metrics()
        
        # Add backtest metadata
        results['metadata'] = {
            'start_date': data.index[0].isoformat(),
            'end_date': data.index[-1].isoformat(),
            'total_bars': len(data),
            'total_trades': len(self.trades),
            'final_portfolio_value': self.portfolio_value,
            'initial_capital': 100000.0
        }
        
        self.logger.info(f"Backtest completed. Total trades: {len(self.trades)}")
        self.logger.info(f"Final portfolio value: ${self.portfolio_value:,.2f}")
        
        return results
    
    def _filter_data_by_date(self, data: pd.DataFrame, 
                           start_date: Optional[str], 
                           end_date: Optional[str]) -> pd.DataFrame:
        """Filter data by date range"""
        filtered_data = data.copy()
        
        if start_date:
            filtered_data = filtered_data[filtered_data.index >= start_date]
        
        if end_date:
            filtered_data = filtered_data[filtered_data.index <= end_date]
        
        return filtered_data
    
    def _reset_backtest_state(self):
        """Reset backtest state for new run"""
        self.trades = []
        self.open_trades = {}
        self.portfolio_value = 100000.0
        self.cash = self.portfolio_value
        self.positions = {}
        self.equity_curve = []
        self.daily_returns = []
        self.daily_pnl = 0.0
        self.consecutive_losses = 0
        self.last_trade_date = None
        self.daily_trade_count = 0
    
    def _run_event_loop(self, data: pd.DataFrame, predictions: pd.DataFrame):
        """Main event loop for backtesting"""
        current_date = None
        
        for timestamp in data.index:
            if timestamp not in predictions.index:
                continue
            
            # Get current bar data
            current_bar = data.loc[timestamp]
            current_pred = predictions.loc[timestamp]
            
            # Check if new day
            bar_date = timestamp.date()
            if current_date != bar_date:
                self._process_new_day(bar_date)
                current_date = bar_date
            
            # Update portfolio value
            self._update_portfolio_value(timestamp, current_bar)
            
            # Process existing positions
            self._process_open_trades(timestamp, current_bar)
            
            # Check for new signals
            if self._should_trade(timestamp, current_pred):
                self._process_signal(timestamp, current_bar, current_pred)
            
            # Record equity curve
            self.equity_curve.append((timestamp, self.portfolio_value))
    
    def _process_new_day(self, date):
        """Process new trading day"""
        # Reset daily counters
        if self.last_trade_date != date:
            self.daily_pnl = 0.0
            self.daily_trade_count = 0
            self.last_trade_date = date
    
    def _update_portfolio_value(self, timestamp: datetime, current_bar: pd.Series):
        """Update portfolio value based on current positions"""
        total_position_value = 0.0
        
        for symbol, position_size in self.positions.items():
            if position_size != 0:
                current_price = current_bar['close']  # Assuming single symbol for now
                position_value = position_size * current_price
                total_position_value += position_value
        
        self.portfolio_value = self.cash + total_position_value
    
    def _process_open_trades(self, timestamp: datetime, current_bar: pd.Series):
        """Process open trades for exits"""
        trades_to_close = []
        
        for symbol, trade in self.open_trades.items():
            current_price = current_bar['close']
            
            # Check exit conditions
            exit_reason = self._check_exit_conditions(trade, timestamp, current_price)
            
            if exit_reason:
                trades_to_close.append((symbol, exit_reason, current_price))
        
        # Close trades
        for symbol, exit_reason, exit_price in trades_to_close:
            self._close_trade(symbol, timestamp, exit_price, exit_reason)
    
    def _check_exit_conditions(self, trade: Trade, timestamp: datetime, current_price: float) -> Optional[str]:
        """Check if trade should be closed"""
        # Time-based exit (max holding period)
        # horizon is in minutes; convert to hours and double
        horizon_minutes = getattr(self.config.labeling, 'horizon', 60)
        max_holding_hours = (horizon_minutes / 60) * 2
        if (timestamp - trade.entry_time).total_seconds() / 3600 > max_holding_hours:
            return 'time_exit'
        
        # Calculate current PnL
        price_change = (current_price - trade.entry_price) / trade.entry_price
        current_pnl_pct = trade.side * price_change
        
        # Profit target (simple version)
        profit_target = 0.02  # 2%
        if current_pnl_pct > profit_target:
            return 'profit_target'
        
        # Stop loss
        stop_loss = -0.01  # -1%
        if current_pnl_pct < stop_loss:
            return 'stop_loss'
        
        return None
    
    def _should_trade(self, timestamp: datetime, prediction: pd.Series) -> bool:
        """Check if we should place a new trade"""
        # Basic gating conditions
        signal = prediction['prediction']
        confidence = prediction['confidence']
        
        # No signal
        if signal == 0:
            return False
        
        # Low confidence
        min_confidence = 0.6
        if confidence < min_confidence:
            return False
        
        # Risk management checks
        if not self._risk_management_check(timestamp):
            return False
        
        # Position limits
        symbol = 'BTCUSDT'  # Assuming single symbol for now
        if symbol in self.open_trades:
            return False  # Already have position
        
        return True
    
    def _risk_management_check(self, timestamp: datetime) -> bool:
        """Check risk management conditions"""
        # Daily drawdown limit
        if self.daily_pnl < -self.daily_drawdown_limit * self.portfolio_value:
            return False
        
        # Consecutive losses limit
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False
        
        # Daily trade limit
        max_daily_trades = 10
        if self.daily_trade_count >= max_daily_trades:
            return False
        
        return True
    
    def _process_signal(self, timestamp: datetime, current_bar: pd.Series, prediction: pd.Series):
        """Process trading signal"""
        signal = int(prediction['prediction'])
        confidence = prediction['confidence']
        
        # Calculate position size
        position_size = self._calculate_position_size(confidence)
        
        if position_size == 0:
            return
        
        # Create trade
        symbol = 'BTCUSDT'  # Assuming single symbol for now
        entry_price = current_bar['close']
        
        # Apply slippage
        if signal > 0:  # Long
            entry_price *= (1 + self.slippage)
        else:  # Short
            entry_price *= (1 - self.slippage)
        
        # Calculate costs
        trade_value = position_size * entry_price
        commission = trade_value * self.taker_fee
        slippage_cost = trade_value * self.slippage
        
        # Check if we have enough cash
        total_cost = trade_value + commission + slippage_cost
        if total_cost > self.cash:
            return  # Not enough cash
        
        # Create trade object
        expert_info = {
            'breakout_confidence': prediction.get('breakout_confidence', 0),
            'trend_confidence': prediction.get('trend_confidence', 0),
            'expert_agreement': prediction.get('expert_agreement', 0)
        }
        
        trade = Trade(
            entry_time=timestamp,
            exit_time=None,
            symbol=symbol,
            side=signal,
            entry_price=entry_price,
            exit_price=None,
            size=position_size,
            pnl=None,
            commission=commission,
            slippage=slippage_cost,
            signal_confidence=confidence,
            expert_info=expert_info,
            exit_reason=None
        )
        
        # Update portfolio state
        self.open_trades[symbol] = trade
        self.positions[symbol] = signal * position_size
        self.cash -= total_cost
        self.daily_trade_count += 1
        
        self.logger.debug(f"Opened {signal} position in {symbol} at {entry_price:.2f}, size: {position_size:.4f}")
    
    def _calculate_position_size(self, confidence: float) -> float:
        """Calculate position size based on confidence and risk management"""
        # Base risk per trade
        base_risk = self.config.risk.base_risk_per_trade
        
        # Adjust by confidence
        adjusted_risk = base_risk * confidence
        
        # Calculate position size (simplified)
        risk_amount = self.portfolio_value * adjusted_risk
        
        # Assume 1% stop loss for position sizing
        stop_loss_pct = 0.01
        position_value = risk_amount / stop_loss_pct
        
        # Convert to position size (assuming price = 1 for simplicity)
        position_size = position_value / self.portfolio_value  # Normalized position size
        
        # Apply limits
        position_size = min(position_size, self.max_position_size)
        
        return position_size
    
    def _close_trade(self, symbol: str, exit_time: datetime, exit_price: float, exit_reason: str):
        """Close an open trade"""
        if symbol not in self.open_trades:
            return
        
        trade = self.open_trades[symbol]
        
        # Apply slippage to exit price
        if trade.side > 0:  # Closing long
            exit_price *= (1 - self.slippage)
        else:  # Closing short
            exit_price *= (1 + self.slippage)
        
        # Close the trade
        trade.close_trade(exit_time, exit_price, exit_reason)
        
        # Update portfolio state
        trade_value = abs(trade.size) * exit_price
        exit_commission = trade_value * self.taker_fee
        
        # Add to cash
        if trade.side > 0:  # Long position
            self.cash += trade_value - exit_commission
        else:  # Short position
            self.cash += trade.size * (trade.entry_price - exit_price) - exit_commission
        
        # Update daily PnL
        self.daily_pnl += trade.pnl
        
        # Update consecutive losses
        if trade.pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        # Remove from open positions
        del self.open_trades[symbol]
        self.positions[symbol] = 0
        
        # Add to completed trades
        self.trades.append(trade)
        
        self.logger.debug(f"Closed {trade.side} position in {symbol} at {exit_price:.2f}, PnL: {trade.pnl:.2f}")
    
    def get_trade_summary(self) -> pd.DataFrame:
        """Get summary of all trades"""
        if not self.trades:
            return pd.DataFrame()
        
        trade_data = []
        for trade in self.trades:
            trade_data.append({
                'entry_time': trade.entry_time,
                'exit_time': trade.exit_time,
                'symbol': trade.symbol,
                'side': trade.side,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'size': trade.size,
                'pnl': trade.pnl,
                'pnl_pct': trade.pnl / (trade.size * trade.entry_price) if trade.size * trade.entry_price != 0 else 0,
                'duration_hours': trade.duration_hours,
                'confidence': trade.signal_confidence,
                'exit_reason': trade.exit_reason
            })
        
        return pd.DataFrame(trade_data)
    
    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame"""
        if not self.equity_curve:
            return pd.DataFrame()
        
        timestamps, values = zip(*self.equity_curve)
        return pd.DataFrame({
            'timestamp': timestamps,
            'portfolio_value': values
        }).set_index('timestamp')
    
    def save_results(self, output_dir: str):
        """Save backtest results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save trade summary
        trade_summary = self.get_trade_summary()
        if not trade_summary.empty:
            trade_summary.to_csv(output_path / 'trades.csv', index=False)
        
        # Save equity curve
        equity_curve = self.get_equity_curve()
        if not equity_curve.empty:
            equity_curve.to_csv(output_path / 'equity_curve.csv')
        
        # Save performance metrics
        if self.performance_metrics:
            metrics = self.performance_metrics.calculate_all_metrics()
            with open(output_path / 'performance_metrics.json', 'w') as f:
                import json
                json.dump(metrics, f, indent=2, default=str)
        
        self.logger.info(f"Backtest results saved to {output_path}")