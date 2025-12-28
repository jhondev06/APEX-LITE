"""MetaTrader 5 Broker Adapter for APEX-Lite"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import asyncio
import time

from .broker_interface import (
    BrokerInterface, BrokerConfig, BrokerStatus, AccountInfo, 
    MarketData, AccountType
)
from .order_manager import Order, OrderType, OrderSide, OrderStatus, TimeInForce

class MT5Broker(BrokerInterface):
    """MetaTrader 5 Broker Adapter"""
    
    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self.authorized = False
        
    async def connect(self) -> bool:
        """Connect to MT5 terminal"""
        self.status = BrokerStatus.CONNECTING
        
        try:
            # Initialize MT5
            if not mt5.initialize(
                path=self.config.api_key if self.config.api_key else None,  # Use api_key field for path if needed
                login=int(self.config.account_id) if self.config.account_id else None,
                password=self.config.api_secret if self.config.api_secret else None,
                server=self.config.api_passphrase if self.config.api_passphrase else None
            ):
                self.logger.error(f"MT5 initialize failed: {mt5.last_error()}")
                self.status = BrokerStatus.ERROR
                return False
                
            # Verify connection
            terminal_info = mt5.terminal_info()
            if not terminal_info:
                self.logger.error("Failed to get terminal info")
                return False
                
            self.logger.info(f"Connected to MT5: {terminal_info.name} ({terminal_info.company})")
            self.status = BrokerStatus.CONNECTED
            self.authorized = True
            
            # Start heartbeat
            self.start_heartbeat()
            return True
            
        except Exception as e:
            self.logger.error(f"Error connecting to MT5: {e}")
            self.status = BrokerStatus.ERROR
            return False

    async def disconnect(self) -> bool:
        """Disconnect from MT5"""
        self.stop_heartbeat()
        mt5.shutdown()
        self.status = BrokerStatus.DISCONNECTED
        self.authorized = False
        self.logger.info("Disconnected from MT5")
        return True

    async def get_account_info(self) -> Optional[AccountInfo]:
        """Get MT5 account info"""
        if not self.is_connected():
            return None
            
        try:
            info = mt5.account_info()
            if not info:
                self.logger.error("Failed to get account info")
                return None
                
            self.account_info = AccountInfo(
                account_id=str(info.login),
                account_type=AccountType.MARGIN if info.leverage > 1 else AccountType.CASH,
                currency=info.currency,
                cash_balance=info.balance,
                total_equity=info.equity,
                buying_power=info.margin_free, # Approximation
                margin_used=info.margin,
                margin_available=info.margin_free,
                initial_margin=info.margin_initial if hasattr(info, 'margin_initial') else 0.0,
                maintenance_margin=info.margin_maintenance if hasattr(info, 'margin_maintenance') else 0.0,
                last_updated=datetime.now()
            )
            return self.account_info
            
        except Exception as e:
            self.logger.error(f"Error getting account info: {e}")
            return None

    async def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get market data from MT5"""
        if not self.is_connected():
            return None
            
        try:
            # Enable symbol if not enabled
            if not mt5.symbol_select(symbol, True):
                self.logger.error(f"Failed to select symbol {symbol}")
                return None
                
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                self.logger.warning(f"No tick data for {symbol}")
                return None
                
            # Get daily stats (approximate with daily bar)
            rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_D1, datetime.now(), 1)
            daily_stats = rates[0] if rates is not None and len(rates) > 0 else None
            
            market_data = MarketData(
                symbol=symbol,
                timestamp=datetime.fromtimestamp(tick.time),
                bid=tick.bid,
                ask=tick.ask,
                last=tick.last,
                bid_size=0, # MT5 doesn't always provide depth size in tick
                ask_size=0,
                last_size=int(tick.volume),
                open=daily_stats['open'] if daily_stats is not None else 0.0,
                high=daily_stats['high'] if daily_stats is not None else 0.0,
                low=daily_stats['low'] if daily_stats is not None else 0.0,
                close=daily_stats['close'] if daily_stats is not None else 0.0,
                volume=int(daily_stats['tick_volume']) if daily_stats is not None else 0
            )
            
            self.market_data[symbol] = market_data
            self._trigger_market_data_callbacks(market_data)
            return market_data
            
        except Exception as e:
            self.logger.error(f"Error getting market data for {symbol}: {e}")
            return None

    async def submit_order(self, order: Order) -> bool:
        """Submit order to MT5"""
        if not self.is_connected():
            return False
            
        try:
            # Map OrderType to MT5 request
            action = mt5.TRADE_ACTION_DEAL
            type_order = mt5.ORDER_TYPE_BUY if order.side == OrderSide.BUY else mt5.ORDER_TYPE_SELL
            
            if order.order_type == OrderType.LIMIT:
                action = mt5.TRADE_ACTION_PENDING
                type_order = mt5.ORDER_TYPE_BUY_LIMIT if order.side == OrderSide.BUY else mt5.ORDER_TYPE_SELL_LIMIT
            elif order.order_type == OrderType.STOP:
                action = mt5.TRADE_ACTION_PENDING
                type_order = mt5.ORDER_TYPE_BUY_STOP if order.side == OrderSide.BUY else mt5.ORDER_TYPE_SELL_STOP
                
            request = {
                "action": action,
                "symbol": order.symbol,
                "volume": float(order.quantity),
                "type": type_order,
                "price": float(order.price) if order.price else mt5.symbol_info_tick(order.symbol).ask if order.side == OrderSide.BUY else mt5.symbol_info_tick(order.symbol).bid,
                "sl": float(order.stop_price) if order.stop_price else 0.0,
                "tp": 0.0, # Take profit not set in basic order
                "deviation": 20, # Slippage tolerance points
                "magic": 123456, # Magic number for APEX-Lite
                "comment": f"APEX-Lite {order.order_id[:8]}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Send order
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Order failed: {result.comment} ({result.retcode})")
                return False
                
            self.logger.info(f"Order sent successfully: {result.order}")
            
            # Update order with broker ID
            order.broker_order_id = str(result.order)
            
            # If it's a market order, it might be filled immediately
            if order.order_type == OrderType.MARKET:
                order.status = OrderStatus.FILLED # Simplified, should check deal
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error submitting order: {e}")
            return False

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel order in MT5"""
        # Note: In MT5, cancelling a pending order uses TRADE_ACTION_REMOVE
        # Closing a position uses TRADE_ACTION_DEAL with opposite side
        # This implementation assumes cancelling a PENDING order.
        # Closing positions should be a separate method or handled via submit_order(close)
        
        # For simplicity, we'll assume we are removing a pending order given by ticket
        try:
            request = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order": int(order_id)
            }
            
            result = mt5.order_send(request)
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Cancel failed: {result.comment}")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"Error cancelling order: {e}")
            return False

    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get order status from MT5"""
        # Not easily mapped 1:1 without tracking deals/history
        # For now, return None or implement basic history check
        return None

    async def subscribe_market_data(self, symbols: List[str]) -> bool:
        """Subscribe to symbols"""
        for symbol in symbols:
            if not mt5.symbol_select(symbol, True):
                self.logger.error(f"Failed to select {symbol}")
                return False
        return True

    async def unsubscribe_market_data(self, symbols: List[str]) -> bool:
        """Unsubscribe (hide) symbols"""
        # MT5 doesn't strictly need unsubscribe, just don't poll
        return True
