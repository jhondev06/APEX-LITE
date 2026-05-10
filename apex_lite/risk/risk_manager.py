"""Risk management system for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

from ..utils import setup_logger, Config


class RiskLevel(Enum):
    """Risk level enumeration"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class RiskEvent:
    """Risk event data structure"""
    timestamp: datetime
    event_type: str
    risk_level: RiskLevel
    description: str
    current_value: float
    threshold: float
    action_taken: str
    metadata: Dict[str, Any]


@dataclass
class PositionInfo:
    """Position information"""
    symbol: str
    side: int  # 1 for long, -1 for short
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    duration_hours: float
    confidence: float
    entry_time: datetime = None  # type: ignore — set via __post_init__

    def __post_init__(self):
        if self.entry_time is None:
            self.entry_time = datetime.now()


class RiskManager:
    """Comprehensive risk management system"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(f"{__name__}.RiskManager")
        
        # Risk state tracking
        self.portfolio_value = 100000.0  # Starting capital
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.consecutive_losses = 0
        self.last_trade_date = None
        self.risk_events: List[RiskEvent] = []
        
        # Position tracking
        self.positions: Dict[str, PositionInfo] = {}
        self.max_positions_reached = False
        
        # Risk limits from config
        self.max_daily_risk = config.risk.max_daily_risk
        self.max_position_size = config.risk.max_position_size
        self.max_consecutive_losses = config.risk.max_consecutive_losses
        self.daily_drawdown_limit = config.risk.daily_drawdown_limit
        self.max_positions = getattr(config.risk, 'max_positions', 3)
        self.max_daily_trades = getattr(config.risk, 'max_daily_trades', 10)
        
        # Dynamic risk adjustment
        self.risk_multiplier = 1.0
        self.cooldown_until = None
        
        # Emergency stop
        self.emergency_stop = False
        self.emergency_reason = None
    
    def update_portfolio_state(self, portfolio_value: float, daily_pnl: float, 
                             positions: Dict[str, PositionInfo]):
        """Update current portfolio state
        
        Args:
            portfolio_value: Current portfolio value
            daily_pnl: Today's PnL
            positions: Current positions
        """
        self.portfolio_value = portfolio_value
        self.daily_pnl = daily_pnl
        self.positions = positions
        
        # Check for risk events
        self._check_risk_conditions()
    
    def can_open_position(self, symbol: str, side: int, size: float, 
                         confidence: float, current_time: datetime) -> Tuple[bool, str]:
        """Check if a new position can be opened
        
        Args:
            symbol: Trading symbol
            side: Position side (1 for long, -1 for short)
            size: Position size
            confidence: Signal confidence
            current_time: Current timestamp
        
        Returns:
            Tuple of (can_open, reason)
        """
        # Emergency stop check
        if self.emergency_stop:
            return False, f"Emergency stop active: {self.emergency_reason}"
        
        # Cooldown check
        if self.cooldown_until and current_time < self.cooldown_until:
            return False, f"In cooldown until {self.cooldown_until}"
        
        # Check if position already exists
        if symbol in self.positions:
            return False, f"Position already exists for {symbol}"
        
        # Maximum positions check
        if len(self.positions) >= self.max_positions:
            return False, f"Maximum positions reached ({self.max_positions})"
        
        # Daily trade limit
        if self._is_new_day(current_time):
            self.daily_trades = 0
        
        if self.daily_trades >= self.max_daily_trades:
            return False, f"Daily trade limit reached ({self.max_daily_trades})"
        
        # Position size check
        if size > self.max_position_size:
            return False, f"Position size {size:.4f} exceeds limit {self.max_position_size:.4f}"
        
        # Portfolio risk check
        position_risk = size * self.portfolio_value
        max_position_risk = self.portfolio_value * self.max_position_size
        
        if position_risk > max_position_risk:
            return False, f"Position risk ${position_risk:.2f} exceeds limit ${max_position_risk:.2f}"
        
        # Daily drawdown check
        daily_drawdown_pct = abs(self.daily_pnl) / self.portfolio_value
        if self.daily_pnl < 0 and daily_drawdown_pct > self.daily_drawdown_limit:
            return False, f"Daily drawdown limit exceeded: {daily_drawdown_pct:.2%}"
        
        # Consecutive losses check
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False, f"Maximum consecutive losses reached: {self.consecutive_losses}"
        
        # Confidence check
        min_confidence = self._get_minimum_confidence()
        if confidence < min_confidence:
            return False, f"Signal confidence {confidence:.3f} below minimum {min_confidence:.3f}"
        
        # All checks passed
        return True, "Position approved"
    
    def calculate_position_size(self, symbol: str, confidence: float, 
                              volatility: float, current_price: float) -> float:
        """Calculate optimal position size
        
        Args:
            symbol: Trading symbol
            confidence: Signal confidence (0-1)
            volatility: Asset volatility
            current_price: Current asset price
        
        Returns:
            Position size as fraction of portfolio
        """
        # Base risk per trade
        base_risk = self.config.risk.base_risk_per_trade
        
        # Adjust by confidence
        confidence_adjusted_risk = base_risk * confidence
        
        # Adjust by volatility (higher vol = smaller position)
        volatility_adjustment = 1.0 / (1.0 + volatility * 10)  # Simple inverse relationship
        vol_adjusted_risk = confidence_adjusted_risk * volatility_adjustment
        
        # Apply risk multiplier (dynamic adjustment)
        final_risk = vol_adjusted_risk * self.risk_multiplier
        
        # Convert to position size
        # Assuming 1% stop loss for position sizing
        stop_loss_pct = 0.01
        position_size = final_risk / stop_loss_pct
        
        # Apply limits
        position_size = min(position_size, self.max_position_size)
        position_size = max(position_size, 0.001)  # Minimum position size
        
        return position_size
    
    def should_close_position(self, symbol: str, current_price: float, 
                            current_time: datetime) -> Tuple[bool, str]:
        """Check if a position should be closed
        
        Args:
            symbol: Trading symbol
            current_price: Current asset price
            current_time: Current timestamp
        
        Returns:
            Tuple of (should_close, reason)
        """
        if symbol not in self.positions:
            return False, "No position found"
        
        position = self.positions[symbol]
        
        # Emergency stop
        if self.emergency_stop:
            return True, f"Emergency stop: {self.emergency_reason}"
        
        # Update position with current price
        position.current_price = current_price
        price_change = (current_price - position.entry_price) / position.entry_price
        position.unrealized_pnl_pct = position.side * price_change
        position.unrealized_pnl = position.unrealized_pnl_pct * position.size * self.portfolio_value
        
        # Stop loss check
        stop_loss_pct = -0.02  # 2% stop loss
        if position.unrealized_pnl_pct < stop_loss_pct:
            return True, f"Stop loss triggered: {position.unrealized_pnl_pct:.2%}"
        
        # Profit target check
        profit_target_pct = 0.04  # 4% profit target
        if position.unrealized_pnl_pct > profit_target_pct:
            return True, f"Profit target reached: {position.unrealized_pnl_pct:.2%}"
        
        # Time-based exit
        # horizon is in minutes; convert to hours and multiply by 3 for max holding
        horizon_minutes = getattr(self.config.labeling, 'horizon', 60)
        max_holding_hours = (horizon_minutes / 60) * 3
        position.duration_hours = (current_time - position.entry_time).total_seconds() / 3600

        if position.duration_hours > max_holding_hours:
            return True, f"Maximum holding period exceeded: {position.duration_hours:.1f}h"
        
        # Portfolio-level risk check
        total_unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
        portfolio_risk_pct = total_unrealized_pnl / self.portfolio_value
        
        if portfolio_risk_pct < -self.daily_drawdown_limit:
            return True, f"Portfolio risk limit exceeded: {portfolio_risk_pct:.2%}"
        
        return False, "Position within limits"
    
    def record_trade_result(self, symbol: str, pnl: float, current_time: datetime):
        """Record the result of a closed trade
        
        Args:
            symbol: Trading symbol
            pnl: Trade PnL
            current_time: Current timestamp
        """
        # Update consecutive losses
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        # Update daily counters
        if self._is_new_day(current_time):
            self.daily_trades = 0
            self.daily_pnl = 0.0
        
        self.daily_trades += 1
        self.daily_pnl += pnl
        
        # Adjust risk multiplier based on performance
        self._adjust_risk_multiplier(pnl)
        
        # Remove position
        if symbol in self.positions:
            del self.positions[symbol]
        
        # Log trade result
        self.logger.info(f"Trade closed: {symbol}, PnL: ${pnl:.2f}, Consecutive losses: {self.consecutive_losses}")
    
    def _check_risk_conditions(self):
        """Check for risk condition violations"""
        current_time = datetime.now()
        
        # Daily drawdown check
        daily_drawdown_pct = abs(self.daily_pnl) / self.portfolio_value if self.daily_pnl < 0 else 0
        
        if daily_drawdown_pct > self.daily_drawdown_limit * 0.8:  # 80% of limit
            risk_level = RiskLevel.HIGH if daily_drawdown_pct > self.daily_drawdown_limit else RiskLevel.MEDIUM
            
            event = RiskEvent(
                timestamp=current_time,
                event_type="daily_drawdown",
                risk_level=risk_level,
                description=f"Daily drawdown at {daily_drawdown_pct:.2%}",
                current_value=daily_drawdown_pct,
                threshold=self.daily_drawdown_limit,
                action_taken="risk_reduction" if risk_level == RiskLevel.HIGH else "monitoring",
                metadata={"daily_pnl": self.daily_pnl, "portfolio_value": self.portfolio_value}
            )
            
            self.risk_events.append(event)
            self.logger.warning(f"Risk event: {event.description}")
            
            if risk_level == RiskLevel.HIGH:
                self._reduce_risk("high_drawdown")
        
        # Consecutive losses check
        if self.consecutive_losses >= self.max_consecutive_losses * 0.8:  # 80% of limit
            risk_level = RiskLevel.CRITICAL if self.consecutive_losses >= self.max_consecutive_losses else RiskLevel.HIGH
            
            event = RiskEvent(
                timestamp=current_time,
                event_type="consecutive_losses",
                risk_level=risk_level,
                description=f"Consecutive losses: {self.consecutive_losses}",
                current_value=self.consecutive_losses,
                threshold=self.max_consecutive_losses,
                action_taken="emergency_stop" if risk_level == RiskLevel.CRITICAL else "risk_reduction",
                metadata={"recent_trades": self.daily_trades}
            )
            
            self.risk_events.append(event)
            self.logger.error(f"Risk event: {event.description}")
            
            if risk_level == RiskLevel.CRITICAL:
                self._trigger_emergency_stop("Maximum consecutive losses reached")
            else:
                self._reduce_risk("consecutive_losses")
        
        # Portfolio concentration check
        if len(self.positions) > 0:
            total_exposure = sum(abs(pos.size) for pos in self.positions.values())
            if total_exposure > self.max_position_size * len(self.positions) * 0.8:
                event = RiskEvent(
                    timestamp=current_time,
                    event_type="portfolio_concentration",
                    risk_level=RiskLevel.MEDIUM,
                    description=f"High portfolio concentration: {total_exposure:.2%}",
                    current_value=total_exposure,
                    threshold=self.max_position_size * len(self.positions),
                    action_taken="monitoring",
                    metadata={"positions": len(self.positions)}
                )
                
                self.risk_events.append(event)
                self.logger.warning(f"Risk event: {event.description}")
    
    def _reduce_risk(self, reason: str):
        """Reduce risk exposure
        
        Args:
            reason: Reason for risk reduction
        """
        # Reduce risk multiplier
        self.risk_multiplier *= 0.5
        self.risk_multiplier = max(self.risk_multiplier, 0.1)  # Minimum 10%
        
        # Set cooldown period
        cooldown_hours = 4
        self.cooldown_until = datetime.now() + timedelta(hours=cooldown_hours)
        
        self.logger.warning(f"Risk reduced due to {reason}. New multiplier: {self.risk_multiplier:.2f}, Cooldown until: {self.cooldown_until}")
    
    def _trigger_emergency_stop(self, reason: str):
        """Trigger emergency stop
        
        Args:
            reason: Reason for emergency stop
        """
        self.emergency_stop = True
        self.emergency_reason = reason
        
        self.logger.critical(f"EMERGENCY STOP TRIGGERED: {reason}")
        
        # This should trigger position closure in the live trading system
        # For now, we just log it
    
    def _adjust_risk_multiplier(self, pnl: float):
        """Adjust risk multiplier based on recent performance
        
        Args:
            pnl: Recent trade PnL
        """
        # Simple adjustment based on trade outcome
        if pnl > 0:
            # Gradually increase risk after wins
            self.risk_multiplier = min(self.risk_multiplier * 1.05, 2.0)  # Max 2x
        else:
            # Reduce risk after losses
            self.risk_multiplier = max(self.risk_multiplier * 0.95, 0.1)  # Min 10%
    
    def _get_minimum_confidence(self) -> float:
        """Get minimum confidence threshold based on current risk state
        
        Returns:
            Minimum confidence threshold
        """
        base_confidence = 0.6
        
        # Increase threshold after consecutive losses
        if self.consecutive_losses > 0:
            confidence_increase = self.consecutive_losses * 0.05
            base_confidence += confidence_increase
        
        # Increase threshold during high drawdown
        daily_drawdown_pct = abs(self.daily_pnl) / self.portfolio_value if self.daily_pnl < 0 else 0
        if daily_drawdown_pct > self.daily_drawdown_limit * 0.5:
            base_confidence += 0.1
        
        return min(base_confidence, 0.9)  # Cap at 90%
    
    def _is_new_day(self, current_time: datetime) -> bool:
        """Check if it's a new trading day
        
        Args:
            current_time: Current timestamp
        
        Returns:
            True if new day
        """
        if self.last_trade_date is None:
            self.last_trade_date = current_time.date()
            return True
        
        if current_time.date() != self.last_trade_date:
            self.last_trade_date = current_time.date()
            return True
        
        return False
    
    def get_risk_status(self) -> Dict[str, Any]:
        """Get current risk status
        
        Returns:
            Risk status dictionary
        """
        daily_drawdown_pct = abs(self.daily_pnl) / self.portfolio_value if self.daily_pnl < 0 else 0
        
        status = {
            'emergency_stop': self.emergency_stop,
            'emergency_reason': self.emergency_reason,
            'risk_multiplier': self.risk_multiplier,
            'cooldown_until': self.cooldown_until.isoformat() if self.cooldown_until else None,
            'consecutive_losses': self.consecutive_losses,
            'daily_pnl': self.daily_pnl,
            'daily_drawdown_pct': daily_drawdown_pct,
            'daily_trades': self.daily_trades,
            'active_positions': len(self.positions),
            'portfolio_value': self.portfolio_value,
            'risk_events_today': len([e for e in self.risk_events if e.timestamp.date() == datetime.now().date()]),
            'limits': {
                'max_daily_risk': self.max_daily_risk,
                'max_position_size': self.max_position_size,
                'max_consecutive_losses': self.max_consecutive_losses,
                'daily_drawdown_limit': self.daily_drawdown_limit,
                'max_positions': self.max_positions,
                'max_daily_trades': self.max_daily_trades
            }
        }
        
        return status
    
    def reset_emergency_stop(self, reason: str = "Manual reset"):
        """Reset emergency stop
        
        Args:
            reason: Reason for reset
        """
        self.emergency_stop = False
        self.emergency_reason = None
        self.consecutive_losses = 0
        self.risk_multiplier = 1.0
        self.cooldown_until = None
        
        self.logger.info(f"Emergency stop reset: {reason}")
    
    def get_recent_risk_events(self, hours: int = 24) -> List[RiskEvent]:
        """Get recent risk events
        
        Args:
            hours: Number of hours to look back
        
        Returns:
            List of recent risk events
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [event for event in self.risk_events if event.timestamp > cutoff_time]