"""Broker interface and configuration for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import asyncio
import threading
import time

from ..utils import setup_logger, Config
from .order_manager import Order, OrderType, OrderSide, OrderStatus, TimeInForce, OrderFill


class BrokerStatus(Enum):
    """Broker connection status"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"
    MAINTENANCE = "maintenance"


class AccountType(Enum):
    """Account types"""
    CASH = "cash"
    MARGIN = "margin"
    PORTFOLIO_MARGIN = "portfolio_margin"


@dataclass
class BrokerConfig:
    """Broker configuration"""
    # Connection settings
    broker_name: str
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""  # For some brokers
    sandbox: bool = True
    
    # Account settings
    account_id: str = ""
    account_type: AccountType = AccountType.CASH
    
    # Trading settings
    default_order_type: OrderType = OrderType.MARKET
    default_time_in_force: TimeInForce = TimeInForce.DAY
    max_orders_per_second: float = 10.0
    max_orders_per_minute: float = 100.0
    
    # Risk settings
    max_position_value: float = 10000.0
    max_daily_loss: float = 1000.0
    enable_risk_checks: bool = True
    
    # Market data settings
    enable_market_data: bool = True
    market_data_symbols: List[str] = field(default_factory=list)
    
    # Execution settings
    execution_timeout: float = 30.0  # seconds
    retry_attempts: int = 3
    retry_delay: float = 1.0  # seconds
    
    # Commission settings
    commission_per_share: float = 0.005
    commission_minimum: float = 1.0
    commission_percentage: float = 0.0
    
    # Slippage settings
    default_slippage: float = 0.001  # 0.1%
    market_impact_model: str = "linear"  # linear, sqrt, log
    
    # Logging
    log_level: str = "INFO"
    log_orders: bool = True
    log_fills: bool = True
    log_market_data: bool = False


@dataclass
class AccountInfo:
    """Account information"""
    account_id: str
    account_type: AccountType
    currency: str
    
    # Balances
    cash_balance: float
    total_equity: float
    buying_power: float
    margin_used: float
    margin_available: float
    
    # Day trading
    day_trading_buying_power: float = 0.0
    pattern_day_trader: bool = False
    day_trades_remaining: int = 3
    
    # Risk metrics
    maintenance_margin: float = 0.0
    initial_margin: float = 0.0
    
    # Status
    account_status: str = "ACTIVE"
    trading_permissions: List[str] = field(default_factory=list)
    
    # Timestamps
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class MarketData:
    """Market data snapshot"""
    symbol: str
    timestamp: datetime
    
    # Price data
    bid: float = 0.0
    ask: float = 0.0
    last: float = 0.0
    
    # Size data
    bid_size: int = 0
    ask_size: int = 0
    last_size: int = 0
    
    # Daily stats
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: int = 0
    
    # Derived metrics
    spread: float = 0.0
    mid_price: float = 0.0
    
    def __post_init__(self):
        if self.bid > 0 and self.ask > 0:
            self.spread = self.ask - self.bid
            self.mid_price = (self.bid + self.ask) / 2
        elif self.last > 0:
            self.mid_price = self.last


class BrokerInterface(ABC):
    """Abstract broker interface"""
    
    def __init__(self, config: BrokerConfig):
        self.config = config
        self.logger = setup_logger(f"{__name__}.{config.broker_name}")
        
        # Connection state
        self.status = BrokerStatus.DISCONNECTED
        self.last_heartbeat = datetime.now()
        self.connection_errors = 0
        
        # Account info
        self.account_info: Optional[AccountInfo] = None
        
        # Market data
        self.market_data: Dict[str, MarketData] = {}
        self.market_data_callbacks: List[Callable[[MarketData], None]] = []
        
        # Order tracking
        self.pending_orders: Dict[str, Order] = {}
        self.order_callbacks: List[Callable[[Order], None]] = []
        
        # Rate limiting
        self.order_timestamps: List[datetime] = []
        self.rate_limit_lock = threading.Lock()
        
        # Threading
        self.market_data_thread: Optional[threading.Thread] = None
        self.heartbeat_thread: Optional[threading.Thread] = None
        self.shutdown_event = threading.Event()
    
    @abstractmethod
    async def connect(self) -> bool:
        """Connect to broker
        
        Returns:
            True if connected successfully
        """
        pass
    
    @abstractmethod
    async def disconnect(self) -> bool:
        """Disconnect from broker
        
        Returns:
            True if disconnected successfully
        """
        pass
    
    @abstractmethod
    async def get_account_info(self) -> Optional[AccountInfo]:
        """Get account information
        
        Returns:
            Account information or None if error
        """
        pass
    
    @abstractmethod
    async def submit_order(self, order: Order) -> bool:
        """Submit order to broker
        
        Args:
            order: Order to submit
        
        Returns:
            True if submitted successfully
        """
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel order
        
        Args:
            order_id: Order ID to cancel
        
        Returns:
            True if cancelled successfully
        """
        pass
    
    @abstractmethod
    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get order status
        
        Args:
            order_id: Order ID
        
        Returns:
            Order object or None if not found
        """
        pass
    
    @abstractmethod
    async def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get market data for symbol
        
        Args:
            symbol: Trading symbol
        
        Returns:
            Market data or None if not available
        """
        pass
    
    @abstractmethod
    async def subscribe_market_data(self, symbols: List[str]) -> bool:
        """Subscribe to market data
        
        Args:
            symbols: List of symbols to subscribe
        
        Returns:
            True if subscribed successfully
        """
        pass
    
    @abstractmethod
    async def unsubscribe_market_data(self, symbols: List[str]) -> bool:
        """Unsubscribe from market data
        
        Args:
            symbols: List of symbols to unsubscribe
        
        Returns:
            True if unsubscribed successfully
        """
        pass
    
    def is_connected(self) -> bool:
        """Check if connected to broker
        
        Returns:
            True if connected
        """
        return self.status == BrokerStatus.CONNECTED
    
    def check_rate_limit(self) -> bool:
        """Check if order can be submitted based on rate limits
        
        Returns:
            True if order can be submitted
        """
        with self.rate_limit_lock:
            now = datetime.now()
            
            # Remove old timestamps
            cutoff_second = now - timedelta(seconds=1)
            cutoff_minute = now - timedelta(minutes=1)
            
            self.order_timestamps = [
                ts for ts in self.order_timestamps 
                if ts > cutoff_minute
            ]
            
            # Check per-second limit
            recent_orders = sum(
                1 for ts in self.order_timestamps 
                if ts > cutoff_second
            )
            
            if recent_orders >= self.config.max_orders_per_second:
                return False
            
            # Check per-minute limit
            if len(self.order_timestamps) >= self.config.max_orders_per_minute:
                return False
            
            return True
    
    def record_order_submission(self):
        """Record order submission for rate limiting"""
        with self.rate_limit_lock:
            self.order_timestamps.append(datetime.now())
    
    def calculate_commission(self, order: Order, fill_price: float, fill_quantity: float) -> float:
        """Calculate commission for order fill
        
        Args:
            order: Order object
            fill_price: Fill price
            fill_quantity: Fill quantity
        
        Returns:
            Commission amount
        """
        # Per-share commission
        per_share_commission = fill_quantity * self.config.commission_per_share
        
        # Percentage commission
        percentage_commission = fill_price * fill_quantity * self.config.commission_percentage
        
        # Total commission
        total_commission = per_share_commission + percentage_commission
        
        # Apply minimum
        return max(total_commission, self.config.commission_minimum)
    
    def estimate_slippage(self, order: Order, market_data: MarketData) -> float:
        """Estimate slippage for order
        
        Args:
            order: Order object
            market_data: Current market data
        
        Returns:
            Estimated slippage as price adjustment
        """
        if order.order_type != OrderType.MARKET:
            return 0.0
        
        # Base slippage
        base_slippage = self.config.default_slippage
        
        # Market impact based on order size
        if market_data.volume > 0:
            volume_ratio = order.quantity / market_data.volume
            
            if self.config.market_impact_model == "linear":
                impact_multiplier = 1 + volume_ratio
            elif self.config.market_impact_model == "sqrt":
                impact_multiplier = 1 + np.sqrt(volume_ratio)
            elif self.config.market_impact_model == "log":
                impact_multiplier = 1 + np.log(1 + volume_ratio)
            else:
                impact_multiplier = 1.0
        else:
            impact_multiplier = 1.0
        
        # Calculate slippage
        slippage = base_slippage * impact_multiplier
        
        # Apply to price
        reference_price = market_data.mid_price or market_data.last
        if order.side == OrderSide.BUY:
            return reference_price * slippage
        else:
            return -reference_price * slippage
    
    def register_market_data_callback(self, callback: Callable[[MarketData], None]):
        """Register market data callback
        
        Args:
            callback: Callback function
        """
        self.market_data_callbacks.append(callback)
        self.logger.info("Market data callback registered")
    
    def register_order_callback(self, callback: Callable[[Order], None]):
        """Register order callback
        
        Args:
            callback: Callback function
        """
        self.order_callbacks.append(callback)
        self.logger.info("Order callback registered")
    
    def _trigger_market_data_callbacks(self, market_data: MarketData):
        """Trigger market data callbacks
        
        Args:
            market_data: Market data to send
        """
        for callback in self.market_data_callbacks:
            try:
                callback(market_data)
            except Exception as e:
                self.logger.error(f"Error in market data callback: {e}")
    
    def _trigger_order_callbacks(self, order: Order):
        """Trigger order callbacks
        
        Args:
            order: Order to send
        """
        for callback in self.order_callbacks:
            try:
                callback(order)
            except Exception as e:
                self.logger.error(f"Error in order callback: {e}")
    
    def start_heartbeat(self, interval: float = 30.0):
        """Start heartbeat monitoring
        
        Args:
            interval: Heartbeat interval in seconds
        """
        def heartbeat_loop():
            while not self.shutdown_event.is_set():
                try:
                    if self.is_connected():
                        # Update heartbeat timestamp
                        self.last_heartbeat = datetime.now()
                        
                        # Check connection health
                        time_since_heartbeat = (datetime.now() - self.last_heartbeat).total_seconds()
                        if time_since_heartbeat > interval * 2:
                            self.logger.warning("Heartbeat timeout detected")
                            self.status = BrokerStatus.ERROR
                    
                    time.sleep(interval)
                    
                except Exception as e:
                    self.logger.error(f"Heartbeat error: {e}")
                    time.sleep(interval)
        
        if self.heartbeat_thread is None or not self.heartbeat_thread.is_alive():
            self.heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
            self.heartbeat_thread.start()
            self.logger.info(f"Heartbeat started with {interval}s interval")
    
    def stop_heartbeat(self):
        """Stop heartbeat monitoring"""
        self.shutdown_event.set()
        if self.heartbeat_thread and self.heartbeat_thread.is_alive():
            self.heartbeat_thread.join(timeout=5.0)
        self.logger.info("Heartbeat stopped")
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """Get connection statistics
        
        Returns:
            Connection statistics
        """
        return {
            'status': self.status.value,
            'last_heartbeat': self.last_heartbeat,
            'connection_errors': self.connection_errors,
            'pending_orders': len(self.pending_orders),
            'subscribed_symbols': len(self.market_data),
            'rate_limit_orders_per_minute': len(self.order_timestamps)
        }


class SimulatedBroker(BrokerInterface):
    """Simulated broker for backtesting and paper trading"""
    
    def __init__(self, config: BrokerConfig, initial_balance: float = 100000.0):
        super().__init__(config)
        
        # Simulation state
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.positions: Dict[str, float] = {}  # symbol -> quantity
        self.order_counter = 0
        
        # Market data simulation
        self.simulated_prices: Dict[str, float] = {}
        self.price_volatility = 0.02  # 2% daily volatility
        
        # Execution simulation
        self.fill_probability = 0.95  # 95% fill rate
        self.partial_fill_probability = 0.1  # 10% partial fill rate
        
        self.logger.info(f"Simulated broker initialized with ${initial_balance:,.2f}")
    
    async def connect(self) -> bool:
        """Connect to simulated broker"""
        self.status = BrokerStatus.CONNECTED
        self.last_heartbeat = datetime.now()
        
        # Create simulated account info
        self.account_info = AccountInfo(
            account_id="SIM_ACCOUNT_001",
            account_type=self.config.account_type,
            currency="USD",
            cash_balance=self.current_balance,
            total_equity=self.current_balance,
            buying_power=self.current_balance * 4,  # 4:1 leverage
            margin_used=0.0,
            margin_available=self.current_balance * 4,
            trading_permissions=["EQUITY", "OPTIONS", "CRYPTO"]
        )
        
        self.logger.info("Connected to simulated broker")
        return True
    
    async def disconnect(self) -> bool:
        """Disconnect from simulated broker"""
        self.status = BrokerStatus.DISCONNECTED
        self.logger.info("Disconnected from simulated broker")
        return True
    
    async def get_account_info(self) -> Optional[AccountInfo]:
        """Get simulated account information"""
        if self.account_info:
            # Update balances
            position_value = sum(
                qty * self.simulated_prices.get(symbol, 100.0)
                for symbol, qty in self.positions.items()
            )
            
            self.account_info.total_equity = self.current_balance + position_value
            self.account_info.last_updated = datetime.now()
        
        return self.account_info
    
    async def submit_order(self, order: Order) -> bool:
        """Submit simulated order"""
        if not self.check_rate_limit():
            self.logger.warning(f"Rate limit exceeded for order {order.order_id}")
            return False
        
        # Record submission
        self.record_order_submission()
        
        # Add to pending orders
        order.status = OrderStatus.PENDING
        order.submitted_time = datetime.now()
        self.pending_orders[order.order_id] = order
        
        # Simulate order processing
        asyncio.create_task(self._process_simulated_order(order))
        
        self.logger.info(f"Simulated order submitted: {order.order_id}")
        return True
    
    async def _process_simulated_order(self, order: Order):
        """Process simulated order with delay"""
        # Simulate processing delay
        await asyncio.sleep(np.random.uniform(0.1, 2.0))
        
        # Check if order should fill
        if np.random.random() > self.fill_probability:
            # Order rejected or expired
            order.status = OrderStatus.REJECTED
            order.rejection_reason = "Simulated rejection"
            self._trigger_order_callbacks(order)
            return
        
        # Determine fill price
        current_price = self.simulated_prices.get(order.symbol, 100.0)
        
        if order.order_type == OrderType.MARKET:
            fill_price = current_price
        elif order.order_type == OrderType.LIMIT:
            if order.side == OrderSide.BUY and order.limit_price >= current_price:
                fill_price = min(order.limit_price, current_price)
            elif order.side == OrderSide.SELL and order.limit_price <= current_price:
                fill_price = max(order.limit_price, current_price)
            else:
                # Limit order not filled
                return
        else:
            fill_price = current_price
        
        # Add slippage for market orders
        if order.order_type == OrderType.MARKET:
            slippage = np.random.normal(0, 0.001)  # 0.1% std dev
            if order.side == OrderSide.BUY:
                fill_price *= (1 + abs(slippage))
            else:
                fill_price *= (1 - abs(slippage))
        
        # Determine fill quantity
        if np.random.random() < self.partial_fill_probability:
            fill_quantity = order.quantity * np.random.uniform(0.5, 0.9)
        else:
            fill_quantity = order.quantity
        
        # Calculate commission
        commission = self.calculate_commission(order, fill_price, fill_quantity)
        
        # Create fill
        fill = OrderFill(
            fill_id=f"FILL_{self.order_counter}",
            timestamp=datetime.now(),
            price=fill_price,
            quantity=fill_quantity,
            commission=commission
        )
        
        order.fills.append(fill)
        order.filled_quantity += fill_quantity
        
        # Update order status
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        else:
            order.status = OrderStatus.PARTIALLY_FILLED
        
        # Update simulated positions and balance
        if order.side == OrderSide.BUY:
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) + fill_quantity
            self.current_balance -= fill_price * fill_quantity + commission
        else:
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) - fill_quantity
            self.current_balance += fill_price * fill_quantity - commission
        
        self.order_counter += 1
        
        # Trigger callbacks
        self._trigger_order_callbacks(order)
        
        self.logger.info(f"Simulated order filled: {order.order_id} {fill_quantity:.4f} @ {fill_price:.6f}")
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel simulated order"""
        if order_id in self.pending_orders:
            order = self.pending_orders[order_id]
            order.status = OrderStatus.CANCELLED
            order.cancelled_time = datetime.now()
            
            self._trigger_order_callbacks(order)
            del self.pending_orders[order_id]
            
            self.logger.info(f"Simulated order cancelled: {order_id}")
            return True
        
        return False
    
    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get simulated order status"""
        return self.pending_orders.get(order_id)
    
    async def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get simulated market data"""
        if symbol not in self.simulated_prices:
            # Initialize with random price
            self.simulated_prices[symbol] = np.random.uniform(50, 200)
        
        # Simulate price movement
        current_price = self.simulated_prices[symbol]
        price_change = np.random.normal(0, self.price_volatility * current_price / np.sqrt(252))
        new_price = max(0.01, current_price + price_change)
        self.simulated_prices[symbol] = new_price
        
        # Create market data
        spread = new_price * 0.001  # 0.1% spread
        
        market_data = MarketData(
            symbol=symbol,
            timestamp=datetime.now(),
            bid=new_price - spread/2,
            ask=new_price + spread/2,
            last=new_price,
            bid_size=np.random.randint(100, 1000),
            ask_size=np.random.randint(100, 1000),
            last_size=np.random.randint(10, 100),
            open=new_price * np.random.uniform(0.98, 1.02),
            high=new_price * np.random.uniform(1.0, 1.05),
            low=new_price * np.random.uniform(0.95, 1.0),
            close=new_price,
            volume=np.random.randint(10000, 100000)
        )
        
        self.market_data[symbol] = market_data
        return market_data
    
    async def subscribe_market_data(self, symbols: List[str]) -> bool:
        """Subscribe to simulated market data"""
        for symbol in symbols:
            await self.get_market_data(symbol)  # Initialize
        
        self.logger.info(f"Subscribed to simulated market data: {symbols}")
        return True
    
    async def unsubscribe_market_data(self, symbols: List[str]) -> bool:
        """Unsubscribe from simulated market data"""
        for symbol in symbols:
            self.market_data.pop(symbol, None)
        
        self.logger.info(f"Unsubscribed from simulated market data: {symbols}")
        return True
    
    def set_simulated_price(self, symbol: str, price: float):
        """Set simulated price for symbol
        
        Args:
            symbol: Trading symbol
            price: Price to set
        """
        self.simulated_prices[symbol] = price
        self.logger.debug(f"Simulated price set: {symbol} = {price:.6f}")
    
    def get_simulated_positions(self) -> Dict[str, float]:
        """Get simulated positions
        
        Returns:
            Dictionary of symbol -> quantity
        """
        return self.positions.copy()
    
    def reset_simulation(self, initial_balance: float = None):
        """Reset simulation state
        
        Args:
            initial_balance: New initial balance (optional)
        """
        if initial_balance is not None:
            self.initial_balance = initial_balance
        
        self.current_balance = self.initial_balance
        self.positions.clear()
        self.pending_orders.clear()
        self.simulated_prices.clear()
        self.order_counter = 0
        
        self.logger.info(f"Simulation reset with ${self.initial_balance:,.2f}")