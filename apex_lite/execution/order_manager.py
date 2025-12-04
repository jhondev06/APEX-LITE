"""Order management system for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import uuid
import threading
import time

from ..utils import setup_logger, Config


class OrderType(Enum):
    """Order types"""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class OrderSide(Enum):
    """Order sides"""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order status"""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(Enum):
    """Time in force options"""
    GTC = "gtc"  # Good Till Cancelled
    IOC = "ioc"  # Immediate Or Cancel
    FOK = "fok"  # Fill Or Kill
    DAY = "day"  # Day order


@dataclass
class OrderFill:
    """Order fill information"""
    fill_id: str
    timestamp: datetime
    price: float
    quantity: float
    commission: float
    side: OrderSide
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Order:
    """Order representation"""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    stop_price: Optional[float] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    
    # Status tracking
    status: OrderStatus = OrderStatus.PENDING
    created_time: datetime = field(default_factory=datetime.now)
    submitted_time: Optional[datetime] = None
    filled_time: Optional[datetime] = None
    cancelled_time: Optional[datetime] = None
    
    # Fill tracking
    filled_quantity: float = 0.0
    remaining_quantity: float = 0.0
    average_fill_price: float = 0.0
    total_commission: float = 0.0
    fills: List[OrderFill] = field(default_factory=list)
    
    # Order parameters
    client_order_id: Optional[str] = None
    broker_order_id: Optional[str] = None
    parent_order_id: Optional[str] = None  # For bracket orders
    
    # Risk parameters
    max_position_size: Optional[float] = None
    risk_amount: Optional[float] = None
    confidence: Optional[float] = None
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.remaining_quantity == 0.0:
            self.remaining_quantity = self.quantity
    
    @property
    def is_buy(self) -> bool:
        return self.side == OrderSide.BUY
    
    @property
    def is_sell(self) -> bool:
        return self.side == OrderSide.SELL
    
    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED
    
    @property
    def is_active(self) -> bool:
        return self.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED]
    
    @property
    def fill_percentage(self) -> float:
        return (self.filled_quantity / self.quantity) * 100 if self.quantity > 0 else 0


class OrderManager:
    """Comprehensive order management system"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(f"{__name__}.OrderManager")
        
        # Order storage
        self.orders: Dict[str, Order] = {}
        self.active_orders: Dict[str, Order] = {}
        self.order_history: List[Order] = []
        
        # Order routing
        self.broker_interface = None  # Will be set externally
        
        # Order validation
        self.min_order_size = getattr(config.execution, 'min_order_size', 0.001)
        self.max_order_size = getattr(config.execution, 'max_order_size', 1.0)
        self.max_orders_per_symbol = getattr(config.execution, 'max_orders_per_symbol', 5)
        self.max_total_orders = getattr(config.execution, 'max_total_orders', 20)
        
        # Slippage and timing
        self.expected_slippage = getattr(config.execution, 'expected_slippage', 0.001)  # 0.1%
        self.max_order_age_minutes = getattr(config.execution, 'max_order_age_minutes', 60)
        
        # Callbacks
        self.order_callbacks: Dict[str, List[Callable]] = {
            'order_submitted': [],
            'order_filled': [],
            'order_partially_filled': [],
            'order_cancelled': [],
            'order_rejected': [],
            'order_expired': []
        }
        
        # Threading
        self.order_lock = threading.Lock()
        self.monitoring_active = False
        self.monitoring_thread = None
        
        # Performance tracking
        self.execution_stats = {
            'total_orders': 0,
            'filled_orders': 0,
            'cancelled_orders': 0,
            'rejected_orders': 0,
            'average_fill_time': 0.0,
            'total_slippage': 0.0,
            'total_commission': 0.0
        }
    
    def create_order(self, symbol: str, side: OrderSide, order_type: OrderType,
                    quantity: float, price: Optional[float] = None,
                    stop_price: Optional[float] = None,
                    time_in_force: TimeInForce = TimeInForce.GTC,
                    client_order_id: Optional[str] = None,
                    metadata: Dict[str, Any] = None) -> Optional[Order]:
        """Create a new order
        
        Args:
            symbol: Trading symbol
            side: Order side (BUY/SELL)
            order_type: Order type
            quantity: Order quantity
            price: Limit price (for limit orders)
            stop_price: Stop price (for stop orders)
            time_in_force: Time in force
            client_order_id: Client-specified order ID
            metadata: Additional order metadata
        
        Returns:
            Created order or None if validation failed
        """
        # Generate order ID
        order_id = client_order_id or str(uuid.uuid4())
        
        # Validate order
        validation_result = self._validate_order(
            symbol, side, order_type, quantity, price, stop_price
        )
        
        if not validation_result['valid']:
            self.logger.warning(f"Order validation failed: {validation_result['reason']}")
            return None
        
        # Create order
        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
            time_in_force=time_in_force,
            client_order_id=client_order_id,
            metadata=metadata or {}
        )
        
        # Store order
        with self.order_lock:
            self.orders[order_id] = order
            self.active_orders[order_id] = order
        
        self.logger.info(f"Order created: {order_id} - {side.value} {quantity} {symbol} @ {price or 'MARKET'}")
        
        return order
    
    def submit_order(self, order_id: str) -> bool:
        """Submit order to broker
        
        Args:
            order_id: Order ID to submit
        
        Returns:
            True if successfully submitted
        """
        with self.order_lock:
            if order_id not in self.orders:
                self.logger.error(f"Order not found: {order_id}")
                return False
            
            order = self.orders[order_id]
            
            if order.status != OrderStatus.PENDING:
                self.logger.warning(f"Order {order_id} is not in pending status: {order.status}")
                return False
        
        # Submit to broker
        if self.broker_interface:
            try:
                broker_order_id = self.broker_interface.submit_order(order)
                
                with self.order_lock:
                    order.broker_order_id = broker_order_id
                    order.status = OrderStatus.SUBMITTED
                    order.submitted_time = datetime.now()
                
                self._trigger_callbacks('order_submitted', order)
                self.execution_stats['total_orders'] += 1
                
                self.logger.info(f"Order submitted: {order_id} -> {broker_order_id}")
                return True
                
            except Exception as e:
                self.logger.error(f"Failed to submit order {order_id}: {e}")
                self._update_order_status(order_id, OrderStatus.REJECTED)
                return False
        else:
            # Simulate submission for backtesting
            with self.order_lock:
                order.status = OrderStatus.SUBMITTED
                order.submitted_time = datetime.now()
                order.broker_order_id = f"SIM_{order_id[:8]}"
            
            self._trigger_callbacks('order_submitted', order)
            self.execution_stats['total_orders'] += 1
            
            self.logger.info(f"Order submitted (simulated): {order_id}")
            return True
    
    def cancel_order(self, order_id: str, reason: str = "User requested") -> bool:
        """Cancel an active order
        
        Args:
            order_id: Order ID to cancel
            reason: Cancellation reason
        
        Returns:
            True if successfully cancelled
        """
        with self.order_lock:
            if order_id not in self.active_orders:
                self.logger.warning(f"Active order not found: {order_id}")
                return False
            
            order = self.active_orders[order_id]
            
            if not order.is_active:
                self.logger.warning(f"Order {order_id} is not active: {order.status}")
                return False
        
        # Cancel with broker
        if self.broker_interface and order.broker_order_id:
            try:
                success = self.broker_interface.cancel_order(order.broker_order_id)
                if not success:
                    self.logger.warning(f"Broker failed to cancel order: {order_id}")
                    return False
            except Exception as e:
                self.logger.error(f"Failed to cancel order {order_id}: {e}")
                return False
        
        # Update order status
        self._update_order_status(order_id, OrderStatus.CANCELLED)
        
        with self.order_lock:
            order.cancelled_time = datetime.now()
            order.metadata['cancellation_reason'] = reason
        
        self._trigger_callbacks('order_cancelled', order)
        self.execution_stats['cancelled_orders'] += 1
        
        self.logger.info(f"Order cancelled: {order_id} - {reason}")
        return True
    
    def update_order_fill(self, order_id: str, fill_price: float, fill_quantity: float,
                         commission: float = 0.0, fill_id: Optional[str] = None,
                         metadata: Dict[str, Any] = None) -> bool:
        """Update order with fill information
        
        Args:
            order_id: Order ID
            fill_price: Fill price
            fill_quantity: Fill quantity
            commission: Commission paid
            fill_id: Fill ID from broker
            metadata: Additional fill metadata
        
        Returns:
            True if successfully updated
        """
        with self.order_lock:
            if order_id not in self.orders:
                self.logger.error(f"Order not found for fill update: {order_id}")
                return False
            
            order = self.orders[order_id]
            
            # Create fill record
            fill = OrderFill(
                fill_id=fill_id or str(uuid.uuid4()),
                timestamp=datetime.now(),
                price=fill_price,
                quantity=fill_quantity,
                commission=commission,
                side=order.side,
                metadata=metadata or {}
            )
            
            # Update order
            order.fills.append(fill)
            order.filled_quantity += fill_quantity
            order.remaining_quantity = max(0, order.quantity - order.filled_quantity)
            order.total_commission += commission
            
            # Calculate average fill price
            total_value = sum(f.price * f.quantity for f in order.fills)
            order.average_fill_price = total_value / order.filled_quantity if order.filled_quantity > 0 else 0
            
            # Update status
            if order.remaining_quantity <= 0.0001:  # Fully filled (with small tolerance)
                order.status = OrderStatus.FILLED
                order.filled_time = datetime.now()
                
                # Remove from active orders
                if order_id in self.active_orders:
                    del self.active_orders[order_id]
                
                self._trigger_callbacks('order_filled', order)
                self.execution_stats['filled_orders'] += 1
                
                # Calculate fill time
                if order.submitted_time:
                    fill_time = (order.filled_time - order.submitted_time).total_seconds()
                    self._update_average_fill_time(fill_time)
                
                self.logger.info(f"Order filled: {order_id} - {order.filled_quantity} @ {order.average_fill_price:.6f}")
                
            else:
                order.status = OrderStatus.PARTIALLY_FILLED
                self._trigger_callbacks('order_partially_filled', order)
                
                self.logger.info(f"Order partially filled: {order_id} - {fill_quantity} @ {fill_price:.6f} (total: {order.filled_quantity}/{order.quantity})")
            
            # Update stats
            self.execution_stats['total_commission'] += commission
            
            # Calculate slippage if we have expected price
            if 'expected_price' in order.metadata:
                expected_price = order.metadata['expected_price']
                slippage = abs(fill_price - expected_price) / expected_price
                self.execution_stats['total_slippage'] += slippage
        
        return True
    
    def _validate_order(self, symbol: str, side: OrderSide, order_type: OrderType,
                       quantity: float, price: Optional[float],
                       stop_price: Optional[float]) -> Dict[str, Any]:
        """Validate order parameters
        
        Args:
            symbol: Trading symbol
            side: Order side
            order_type: Order type
            quantity: Order quantity
            price: Limit price
            stop_price: Stop price
        
        Returns:
            Validation result dictionary
        """
        # Check quantity limits
        if quantity < self.min_order_size:
            return {'valid': False, 'reason': f'Quantity {quantity} below minimum {self.min_order_size}'}
        
        if quantity > self.max_order_size:
            return {'valid': False, 'reason': f'Quantity {quantity} above maximum {self.max_order_size}'}
        
        # Check order count limits
        symbol_orders = sum(1 for order in self.active_orders.values() if order.symbol == symbol)
        if symbol_orders >= self.max_orders_per_symbol:
            return {'valid': False, 'reason': f'Too many orders for {symbol}: {symbol_orders}'}
        
        if len(self.active_orders) >= self.max_total_orders:
            return {'valid': False, 'reason': f'Too many total orders: {len(self.active_orders)}'}
        
        # Check price requirements
        if order_type in [OrderType.LIMIT, OrderType.STOP_LIMIT] and price is None:
            return {'valid': False, 'reason': f'{order_type.value} order requires price'}
        
        if order_type in [OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAILING_STOP] and stop_price is None:
            return {'valid': False, 'reason': f'{order_type.value} order requires stop_price'}
        
        # Check price values
        if price is not None and price <= 0:
            return {'valid': False, 'reason': 'Price must be positive'}
        
        if stop_price is not None and stop_price <= 0:
            return {'valid': False, 'reason': 'Stop price must be positive'}
        
        return {'valid': True, 'reason': 'Order is valid'}
    
    def _update_order_status(self, order_id: str, new_status: OrderStatus):
        """Update order status
        
        Args:
            order_id: Order ID
            new_status: New status
        """
        with self.order_lock:
            if order_id in self.orders:
                old_status = self.orders[order_id].status
                self.orders[order_id].status = new_status
                
                # Remove from active orders if no longer active
                if not self.orders[order_id].is_active and order_id in self.active_orders:
                    del self.active_orders[order_id]
                
                self.logger.debug(f"Order {order_id} status: {old_status.value} -> {new_status.value}")
    
    def _update_average_fill_time(self, fill_time_seconds: float):
        """Update average fill time statistic
        
        Args:
            fill_time_seconds: Fill time in seconds
        """
        current_avg = self.execution_stats['average_fill_time']
        filled_orders = self.execution_stats['filled_orders']
        
        if filled_orders == 1:
            self.execution_stats['average_fill_time'] = fill_time_seconds
        else:
            # Exponential moving average
            alpha = 0.1
            self.execution_stats['average_fill_time'] = (1 - alpha) * current_avg + alpha * fill_time_seconds
    
    def _trigger_callbacks(self, event_type: str, order: Order):
        """Trigger registered callbacks
        
        Args:
            event_type: Type of event
            order: Order object
        """
        for callback in self.order_callbacks.get(event_type, []):
            try:
                callback(order)
            except Exception as e:
                self.logger.error(f"Error in order callback {event_type}: {e}")
    
    def register_callback(self, event_type: str, callback: Callable[[Order], None]):
        """Register callback for order events
        
        Args:
            event_type: Event type to register for
            callback: Callback function
        """
        if event_type not in self.order_callbacks:
            self.order_callbacks[event_type] = []
        
        self.order_callbacks[event_type].append(callback)
        self.logger.info(f"Callback registered for {event_type}")
    
    def start_monitoring(self, check_interval_seconds: int = 5):
        """Start order monitoring thread
        
        Args:
            check_interval_seconds: Check interval
        """
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        
        def monitor():
            while self.monitoring_active:
                try:
                    self._check_order_timeouts()
                    self._update_order_statuses()
                    time.sleep(check_interval_seconds)
                except Exception as e:
                    self.logger.error(f"Error in order monitoring: {e}")
                    time.sleep(check_interval_seconds)
        
        self.monitoring_thread = threading.Thread(target=monitor, daemon=True)
        self.monitoring_thread.start()
        
        self.logger.info("Order monitoring started")
    
    def stop_monitoring(self):
        """Stop order monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
        
        self.logger.info("Order monitoring stopped")
    
    def _check_order_timeouts(self):
        """Check for expired orders"""
        current_time = datetime.now()
        expired_orders = []
        
        with self.order_lock:
            for order_id, order in self.active_orders.items():
                if order.time_in_force == TimeInForce.DAY:
                    # Check if it's a new trading day
                    if order.created_time.date() < current_time.date():
                        expired_orders.append(order_id)
                
                elif (current_time - order.created_time).total_seconds() > self.max_order_age_minutes * 60:
                    expired_orders.append(order_id)
        
        # Expire old orders
        for order_id in expired_orders:
            self._update_order_status(order_id, OrderStatus.EXPIRED)
            self._trigger_callbacks('order_expired', self.orders[order_id])
            self.logger.info(f"Order expired: {order_id}")
    
    def _update_order_statuses(self):
        """Update order statuses from broker"""
        if not self.broker_interface:
            return
        
        # Get status updates from broker
        try:
            status_updates = self.broker_interface.get_order_updates()
            
            for update in status_updates:
                order_id = update.get('order_id')
                if order_id in self.orders:
                    # Process status update
                    self._process_broker_update(order_id, update)
                    
        except Exception as e:
            self.logger.error(f"Error updating order statuses: {e}")
    
    def _process_broker_update(self, order_id: str, update: Dict[str, Any]):
        """Process broker status update
        
        Args:
            order_id: Order ID
            update: Update data from broker
        """
        # This would process real broker updates
        # For now, it's a placeholder
        pass
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID
        
        Args:
            order_id: Order ID
        
        Returns:
            Order object or None
        """
        return self.orders.get(order_id)
    
    def get_active_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get active orders
        
        Args:
            symbol: Filter by symbol (optional)
        
        Returns:
            List of active orders
        """
        with self.order_lock:
            orders = list(self.active_orders.values())
        
        if symbol:
            orders = [order for order in orders if order.symbol == symbol]
        
        return orders
    
    def get_order_history(self, symbol: Optional[str] = None, 
                         start_time: Optional[datetime] = None,
                         end_time: Optional[datetime] = None) -> List[Order]:
        """Get order history
        
        Args:
            symbol: Filter by symbol
            start_time: Start time filter
            end_time: End time filter
        
        Returns:
            List of historical orders
        """
        orders = list(self.orders.values())
        
        # Apply filters
        if symbol:
            orders = [order for order in orders if order.symbol == symbol]
        
        if start_time:
            orders = [order for order in orders if order.created_time >= start_time]
        
        if end_time:
            orders = [order for order in orders if order.created_time <= end_time]
        
        return sorted(orders, key=lambda x: x.created_time, reverse=True)
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics
        
        Returns:
            Execution statistics
        """
        stats = self.execution_stats.copy()
        
        # Calculate derived metrics
        if stats['total_orders'] > 0:
            stats['fill_rate'] = stats['filled_orders'] / stats['total_orders']
            stats['cancellation_rate'] = stats['cancelled_orders'] / stats['total_orders']
            stats['rejection_rate'] = stats['rejected_orders'] / stats['total_orders']
        else:
            stats['fill_rate'] = 0.0
            stats['cancellation_rate'] = 0.0
            stats['rejection_rate'] = 0.0
        
        if stats['filled_orders'] > 0:
            stats['average_slippage'] = stats['total_slippage'] / stats['filled_orders']
            stats['average_commission_per_fill'] = stats['total_commission'] / stats['filled_orders']
        else:
            stats['average_slippage'] = 0.0
            stats['average_commission_per_fill'] = 0.0
        
        # Current state
        stats['active_orders'] = len(self.active_orders)
        stats['total_orders_created'] = len(self.orders)
        
        return stats
    
    def cancel_all_orders(self, symbol: Optional[str] = None, reason: str = "Cancel all requested") -> int:
        """Cancel all active orders
        
        Args:
            symbol: Cancel only orders for this symbol (optional)
            reason: Cancellation reason
        
        Returns:
            Number of orders cancelled
        """
        orders_to_cancel = []
        
        with self.order_lock:
            for order_id, order in self.active_orders.items():
                if symbol is None or order.symbol == symbol:
                    orders_to_cancel.append(order_id)
        
        cancelled_count = 0
        for order_id in orders_to_cancel:
            if self.cancel_order(order_id, reason):
                cancelled_count += 1
        
        self.logger.info(f"Cancelled {cancelled_count} orders: {reason}")
        return cancelled_count
    
    def set_broker_interface(self, broker_interface):
        """Set broker interface
        
        Args:
            broker_interface: Broker interface instance
        """
        self.broker_interface = broker_interface
        self.logger.info("Broker interface set")