"""Position management system for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import threading

from ..utils import setup_logger, Config
from .order_manager import Order, OrderSide, OrderStatus


class PositionSide(Enum):
    """Position sides"""
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass
class PositionEntry:
    """Individual position entry (from a fill)"""
    entry_id: str
    timestamp: datetime
    price: float
    quantity: float
    commission: float
    order_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    """Position representation"""
    symbol: str
    side: PositionSide
    quantity: float
    average_price: float
    market_value: float
    unrealized_pnl: float
    realized_pnl: float
    total_commission: float
    
    # Timing
    opened_time: datetime
    last_updated: datetime
    
    # Entries and exits
    entries: List[PositionEntry] = field(default_factory=list)
    
    # Risk metrics
    max_unrealized_pnl: float = 0.0
    min_unrealized_pnl: float = 0.0
    max_adverse_excursion: float = 0.0  # MAE
    max_favorable_excursion: float = 0.0  # MFE
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_long(self) -> bool:
        return self.side == PositionSide.LONG
    
    @property
    def is_short(self) -> bool:
        return self.side == PositionSide.SHORT
    
    @property
    def is_flat(self) -> bool:
        return self.side == PositionSide.FLAT or abs(self.quantity) < 0.0001
    
    @property
    def duration(self) -> timedelta:
        return self.last_updated - self.opened_time
    
    @property
    def duration_hours(self) -> float:
        return self.duration.total_seconds() / 3600
    
    @property
    def unrealized_pnl_pct(self) -> float:
        if self.market_value == 0:
            return 0.0
        return self.unrealized_pnl / abs(self.market_value)
    
    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def total_pnl_pct(self) -> float:
        if self.market_value == 0:
            return 0.0
        return self.total_pnl / abs(self.market_value)


class PositionManager:
    """Comprehensive position management system"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(f"{__name__}.PositionManager")
        
        # Position storage
        self.positions: Dict[str, Position] = {}  # symbol -> position
        self.position_history: List[Position] = []
        
        # Portfolio tracking
        self.portfolio_value = 100000.0  # Starting capital
        self.cash_balance = 100000.0
        self.total_equity = 100000.0
        self.margin_used = 0.0
        self.margin_available = 100000.0
        
        # Risk limits
        self.max_position_size = getattr(config.risk, 'max_position_size', 0.1)  # 10% of portfolio
        self.max_total_exposure = getattr(config.risk, 'max_total_exposure', 0.8)  # 80% of portfolio
        self.margin_requirement = getattr(config.execution, 'margin_requirement', 0.1)  # 10% margin
        
        # Performance tracking
        self.daily_pnl = 0.0
        self.total_realized_pnl = 0.0
        self.total_unrealized_pnl = 0.0
        self.total_commission = 0.0
        self.peak_portfolio_value = 100000.0
        self.max_drawdown = 0.0
        
        # Callbacks
        self.position_callbacks: Dict[str, List[Callable]] = {
            'position_opened': [],
            'position_updated': [],
            'position_closed': [],
            'portfolio_updated': []
        }
        
        # Threading
        self.position_lock = threading.Lock()
        
        # Market data
        self.current_prices: Dict[str, float] = {}
        self.last_price_update = datetime.now()
    
    def update_position_from_fill(self, order: Order, fill_price: float, 
                                 fill_quantity: float, commission: float = 0.0) -> bool:
        """Update position from order fill
        
        Args:
            order: Filled order
            fill_price: Fill price
            fill_quantity: Fill quantity
            commission: Commission paid
        
        Returns:
            True if successfully updated
        """
        with self.position_lock:
            symbol = order.symbol
            
            # Determine position side from order
            if order.side == OrderSide.BUY:
                position_side = PositionSide.LONG
                signed_quantity = fill_quantity
            else:
                position_side = PositionSide.SHORT
                signed_quantity = -fill_quantity
            
            # Create position entry
            entry = PositionEntry(
                entry_id=f"{order.order_id}_{len(order.fills)}",
                timestamp=datetime.now(),
                price=fill_price,
                quantity=fill_quantity,
                commission=commission,
                order_id=order.order_id
            )
            
            # Update or create position
            if symbol in self.positions:
                self._update_existing_position(symbol, entry, signed_quantity, fill_price, commission)
            else:
                self._create_new_position(symbol, position_side, entry, signed_quantity, fill_price, commission)
            
            # Update portfolio metrics
            self._update_portfolio_metrics()
            
            # Trigger callbacks
            position = self.positions.get(symbol)
            if position:
                if len(position.entries) == 1:
                    self._trigger_callbacks('position_opened', position)
                else:
                    self._trigger_callbacks('position_updated', position)
            
            self.logger.info(f"Position updated from fill: {symbol} {signed_quantity:+.4f} @ {fill_price:.6f}")
            
            return True
    
    def _create_new_position(self, symbol: str, side: PositionSide, entry: PositionEntry,
                           signed_quantity: float, fill_price: float, commission: float):
        """Create new position
        
        Args:
            symbol: Trading symbol
            side: Position side
            entry: Position entry
            signed_quantity: Signed quantity
            fill_price: Fill price
            commission: Commission
        """
        current_time = datetime.now()
        market_value = abs(signed_quantity) * fill_price
        
        position = Position(
            symbol=symbol,
            side=side,
            quantity=signed_quantity,
            average_price=fill_price,
            market_value=market_value,
            unrealized_pnl=0.0,
            realized_pnl=0.0,
            total_commission=commission,
            opened_time=current_time,
            last_updated=current_time,
            entries=[entry]
        )
        
        self.positions[symbol] = position
        self.logger.info(f"New position opened: {symbol} {side.value} {abs(signed_quantity):.4f} @ {fill_price:.6f}")
    
    def _update_existing_position(self, symbol: str, entry: PositionEntry,
                                signed_quantity: float, fill_price: float, commission: float):
        """Update existing position
        
        Args:
            symbol: Trading symbol
            entry: Position entry
            signed_quantity: Signed quantity
            fill_price: Fill price
            commission: Commission
        """
        position = self.positions[symbol]
        current_quantity = position.quantity
        new_quantity = current_quantity + signed_quantity
        
        # Check if this is closing the position
        if abs(new_quantity) < 0.0001:  # Position closed
            # Calculate realized PnL
            if position.is_long:
                realized_pnl = signed_quantity * (fill_price - position.average_price)
            else:
                realized_pnl = -signed_quantity * (fill_price - position.average_price)
            
            position.realized_pnl += realized_pnl - commission
            position.total_commission += commission
            position.quantity = 0.0
            position.side = PositionSide.FLAT
            position.market_value = 0.0
            position.unrealized_pnl = 0.0
            position.last_updated = datetime.now()
            position.entries.append(entry)
            
            # Move to history and remove from active positions
            self.position_history.append(position)
            del self.positions[symbol]
            
            # Update totals
            self.total_realized_pnl += realized_pnl
            self.total_commission += commission
            
            self._trigger_callbacks('position_closed', position)
            self.logger.info(f"Position closed: {symbol} PnL: ${realized_pnl:.2f}")
            
        elif (current_quantity > 0 and signed_quantity > 0) or (current_quantity < 0 and signed_quantity < 0):
            # Adding to position
            total_cost = abs(current_quantity) * position.average_price + abs(signed_quantity) * fill_price
            total_quantity = abs(current_quantity) + abs(signed_quantity)
            
            position.average_price = total_cost / total_quantity
            position.quantity = new_quantity
            position.market_value = abs(new_quantity) * position.average_price
            position.total_commission += commission
            position.last_updated = datetime.now()
            position.entries.append(entry)
            
            self.logger.info(f"Position increased: {symbol} {new_quantity:+.4f} @ avg {position.average_price:.6f}")
            
        else:
            # Reducing position (partial close)
            reduction_quantity = abs(signed_quantity)
            
            # Calculate realized PnL for the reduced portion
            if position.is_long:
                realized_pnl = reduction_quantity * (fill_price - position.average_price)
            else:
                realized_pnl = reduction_quantity * (position.average_price - fill_price)
            
            position.realized_pnl += realized_pnl - commission
            position.quantity = new_quantity
            position.market_value = abs(new_quantity) * position.average_price
            position.total_commission += commission
            position.last_updated = datetime.now()
            position.entries.append(entry)
            
            # Update totals
            self.total_realized_pnl += realized_pnl
            self.total_commission += commission
            
            self.logger.info(f"Position reduced: {symbol} {new_quantity:+.4f}, realized PnL: ${realized_pnl:.2f}")
    
    def update_market_prices(self, prices: Dict[str, float]):
        """Update current market prices
        
        Args:
            prices: Dictionary of symbol -> price
        """
        with self.position_lock:
            self.current_prices.update(prices)
            self.last_price_update = datetime.now()
            
            # Update unrealized PnL for all positions
            for symbol, position in self.positions.items():
                if symbol in prices:
                    self._update_position_pnl(position, prices[symbol])
            
            # Update portfolio metrics
            self._update_portfolio_metrics()
    
    def _update_position_pnl(self, position: Position, current_price: float):
        """Update position unrealized PnL
        
        Args:
            position: Position to update
            current_price: Current market price
        """
        if position.is_flat:
            return
        
        # Calculate unrealized PnL
        if position.is_long:
            unrealized_pnl = position.quantity * (current_price - position.average_price)
        else:
            unrealized_pnl = -position.quantity * (current_price - position.average_price)
        
        position.unrealized_pnl = unrealized_pnl
        position.market_value = abs(position.quantity) * current_price
        position.last_updated = datetime.now()
        
        # Update MAE and MFE
        if unrealized_pnl > position.max_favorable_excursion:
            position.max_favorable_excursion = unrealized_pnl
        
        if unrealized_pnl < position.max_adverse_excursion:
            position.max_adverse_excursion = unrealized_pnl
        
        # Update min/max unrealized PnL
        if unrealized_pnl > position.max_unrealized_pnl:
            position.max_unrealized_pnl = unrealized_pnl
        
        if unrealized_pnl < position.min_unrealized_pnl:
            position.min_unrealized_pnl = unrealized_pnl
    
    def _update_portfolio_metrics(self):
        """Update portfolio-level metrics"""
        # Calculate total unrealized PnL
        self.total_unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
        
        # Calculate total market value
        total_market_value = sum(pos.market_value for pos in self.positions.values())
        
        # Update margin used
        self.margin_used = total_market_value * self.margin_requirement
        
        # Calculate total equity
        self.total_equity = self.cash_balance + self.total_unrealized_pnl
        
        # Update available margin
        self.margin_available = max(0, self.total_equity - self.margin_used)
        
        # Update peak value and drawdown
        if self.total_equity > self.peak_portfolio_value:
            self.peak_portfolio_value = self.total_equity
        
        current_drawdown = (self.peak_portfolio_value - self.total_equity) / self.peak_portfolio_value
        if current_drawdown > self.max_drawdown:
            self.max_drawdown = current_drawdown
        
        # Calculate daily PnL (simplified - would need proper daily tracking)
        self.daily_pnl = self.total_unrealized_pnl  # Simplified
        
        # Trigger portfolio update callbacks
        self._trigger_callbacks('portfolio_updated', None)
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for symbol
        
        Args:
            symbol: Trading symbol
        
        Returns:
            Position or None if not found
        """
        return self.positions.get(symbol)
    
    def get_all_positions(self) -> List[Position]:
        """Get all active positions
        
        Returns:
            List of active positions
        """
        with self.position_lock:
            return list(self.positions.values())
    
    def get_position_summary(self) -> Dict[str, Any]:
        """Get position summary
        
        Returns:
            Position summary dictionary
        """
        with self.position_lock:
            positions = list(self.positions.values())
            
            summary = {
                'total_positions': len(positions),
                'long_positions': sum(1 for p in positions if p.is_long),
                'short_positions': sum(1 for p in positions if p.is_short),
                'total_market_value': sum(p.market_value for p in positions),
                'total_unrealized_pnl': sum(p.unrealized_pnl for p in positions),
                'total_realized_pnl': self.total_realized_pnl,
                'total_commission': self.total_commission,
                'portfolio_value': self.total_equity,
                'cash_balance': self.cash_balance,
                'margin_used': self.margin_used,
                'margin_available': self.margin_available,
                'max_drawdown': self.max_drawdown,
                'daily_pnl': self.daily_pnl
            }
            
            # Add individual position details
            position_details = []
            for pos in positions:
                detail = {
                    'symbol': pos.symbol,
                    'side': pos.side.value,
                    'quantity': pos.quantity,
                    'average_price': pos.average_price,
                    'current_price': self.current_prices.get(pos.symbol, pos.average_price),
                    'market_value': pos.market_value,
                    'unrealized_pnl': pos.unrealized_pnl,
                    'unrealized_pnl_pct': pos.unrealized_pnl_pct,
                    'duration_hours': pos.duration_hours,
                    'mae': pos.max_adverse_excursion,
                    'mfe': pos.max_favorable_excursion
                }
                position_details.append(detail)
            
            summary['positions'] = position_details
            
            return summary
    
    def get_portfolio_metrics(self) -> Dict[str, Any]:
        """Get portfolio performance metrics
        
        Returns:
            Portfolio metrics dictionary
        """
        total_pnl = self.total_realized_pnl + self.total_unrealized_pnl
        
        metrics = {
            'total_equity': self.total_equity,
            'cash_balance': self.cash_balance,
            'total_pnl': total_pnl,
            'total_pnl_pct': total_pnl / self.portfolio_value if self.portfolio_value > 0 else 0,
            'realized_pnl': self.total_realized_pnl,
            'unrealized_pnl': self.total_unrealized_pnl,
            'total_commission': self.total_commission,
            'net_pnl': total_pnl - self.total_commission,
            'peak_value': self.peak_portfolio_value,
            'max_drawdown': self.max_drawdown,
            'current_drawdown': (self.peak_portfolio_value - self.total_equity) / self.peak_portfolio_value,
            'margin_used': self.margin_used,
            'margin_available': self.margin_available,
            'margin_utilization': self.margin_used / self.total_equity if self.total_equity > 0 else 0,
            'daily_pnl': self.daily_pnl,
            'active_positions': len(self.positions),
            'total_exposure': sum(p.market_value for p in self.positions.values()),
            'long_exposure': sum(p.market_value for p in self.positions.values() if p.is_long),
            'short_exposure': sum(p.market_value for p in self.positions.values() if p.is_short)
        }
        
        return metrics
    
    def can_open_position(self, symbol: str, quantity: float, price: float) -> Tuple[bool, str]:
        """Check if position can be opened
        
        Args:
            symbol: Trading symbol
            quantity: Position quantity
            price: Entry price
        
        Returns:
            Tuple of (can_open, reason)
        """
        position_value = abs(quantity) * price
        
        # Check if position already exists
        if symbol in self.positions:
            return False, f"Position already exists for {symbol}"
        
        # Check position size limit
        position_size_pct = position_value / self.total_equity
        if position_size_pct > self.max_position_size:
            return False, f"Position size {position_size_pct:.2%} exceeds limit {self.max_position_size:.2%}"
        
        # Check total exposure limit
        current_exposure = sum(p.market_value for p in self.positions.values())
        total_exposure_pct = (current_exposure + position_value) / self.total_equity
        if total_exposure_pct > self.max_total_exposure:
            return False, f"Total exposure {total_exposure_pct:.2%} would exceed limit {self.max_total_exposure:.2%}"
        
        # Check margin requirements
        required_margin = position_value * self.margin_requirement
        if required_margin > self.margin_available:
            return False, f"Insufficient margin: need ${required_margin:.2f}, available ${self.margin_available:.2f}"
        
        return True, "Position can be opened"
    
    def close_position(self, symbol: str, reason: str = "Manual close") -> bool:
        """Close position (mark for closure)
        
        Args:
            symbol: Symbol to close
            reason: Closure reason
        
        Returns:
            True if position exists and marked for closure
        """
        if symbol not in self.positions:
            self.logger.warning(f"No position to close for {symbol}")
            return False
        
        position = self.positions[symbol]
        position.metadata['close_requested'] = True
        position.metadata['close_reason'] = reason
        position.metadata['close_request_time'] = datetime.now()
        
        self.logger.info(f"Position close requested: {symbol} - {reason}")
        return True
    
    def close_all_positions(self, reason: str = "Close all requested") -> int:
        """Close all positions
        
        Args:
            reason: Closure reason
        
        Returns:
            Number of positions marked for closure
        """
        count = 0
        for symbol in list(self.positions.keys()):
            if self.close_position(symbol, reason):
                count += 1
        
        self.logger.info(f"All positions close requested: {count} positions - {reason}")
        return count
    
    def get_positions_to_close(self) -> List[str]:
        """Get symbols of positions marked for closure
        
        Returns:
            List of symbols to close
        """
        symbols_to_close = []
        
        for symbol, position in self.positions.items():
            if position.metadata.get('close_requested', False):
                symbols_to_close.append(symbol)
        
        return symbols_to_close
    
    def register_callback(self, event_type: str, callback: Callable):
        """Register callback for position events
        
        Args:
            event_type: Event type
            callback: Callback function
        """
        if event_type not in self.position_callbacks:
            self.position_callbacks[event_type] = []
        
        self.position_callbacks[event_type].append(callback)
        self.logger.info(f"Callback registered for {event_type}")
    
    def _trigger_callbacks(self, event_type: str, position: Optional[Position]):
        """Trigger registered callbacks
        
        Args:
            event_type: Event type
            position: Position object (can be None for portfolio events)
        """
        for callback in self.position_callbacks.get(event_type, []):
            try:
                if event_type == 'portfolio_updated':
                    callback(self.get_portfolio_metrics())
                else:
                    callback(position)
            except Exception as e:
                self.logger.error(f"Error in position callback {event_type}: {e}")
    
    def reset_daily_pnl(self):
        """Reset daily PnL tracking (call at start of new trading day)"""
        self.daily_pnl = 0.0
        self.logger.info("Daily PnL reset")
    
    def export_positions(self) -> pd.DataFrame:
        """Export current positions to DataFrame
        
        Returns:
            DataFrame of current positions
        """
        position_data = []
        
        for pos in self.positions.values():
            current_price = self.current_prices.get(pos.symbol, pos.average_price)
            
            position_data.append({
                'symbol': pos.symbol,
                'side': pos.side.value,
                'quantity': pos.quantity,
                'average_price': pos.average_price,
                'current_price': current_price,
                'market_value': pos.market_value,
                'unrealized_pnl': pos.unrealized_pnl,
                'unrealized_pnl_pct': pos.unrealized_pnl_pct,
                'realized_pnl': pos.realized_pnl,
                'total_commission': pos.total_commission,
                'duration_hours': pos.duration_hours,
                'mae': pos.max_adverse_excursion,
                'mfe': pos.max_favorable_excursion,
                'opened_time': pos.opened_time,
                'last_updated': pos.last_updated
            })
        
        return pd.DataFrame(position_data)
    
    def export_position_history(self) -> pd.DataFrame:
        """Export position history to DataFrame
        
        Returns:
            DataFrame of historical positions
        """
        history_data = []
        
        for pos in self.position_history:
            history_data.append({
                'symbol': pos.symbol,
                'side': pos.side.value,
                'quantity': pos.quantity,
                'average_price': pos.average_price,
                'realized_pnl': pos.realized_pnl,
                'total_commission': pos.total_commission,
                'duration_hours': pos.duration_hours,
                'mae': pos.max_adverse_excursion,
                'mfe': pos.max_favorable_excursion,
                'opened_time': pos.opened_time,
                'last_updated': pos.last_updated,
                'entries_count': len(pos.entries)
            })
        
        return pd.DataFrame(history_data)