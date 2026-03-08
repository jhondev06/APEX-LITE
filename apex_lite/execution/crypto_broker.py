"""Crypto broker implementation using CCXT for APEX-Lite"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
import ccxt.async_support as ccxt

from .broker_interface import (
    BrokerInterface, BrokerConfig, BrokerStatus, AccountInfo, AccountType,
    MarketData, Order, OrderStatus, OrderType, OrderSide, OrderFill
)
from ..utils import setup_logger


class CCXTBroker(BrokerInterface):
    """Crypto broker using CCXT"""

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self.exchange_class = getattr(ccxt, self.config.broker_name, None)
        if not self.exchange_class:
            raise ValueError(f"Exchange {self.config.broker_name} not supported by CCXT")
            
        exchange_config = {
            'apiKey': self.config.api_key,
            'secret': self.config.api_secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        }
        
        if self.config.api_passphrase:
            exchange_config['password'] = self.config.api_passphrase
            
        self.exchange = self.exchange_class(exchange_config)
        if self.config.sandbox:
            self.exchange.set_sandbox_mode(True)
            
        self._market_data_cache: Dict[str, MarketData] = {}
        self.logger.info(f"CCXTBroker Initialized for {self.config.broker_name.upper()} (Sandbox: {self.config.sandbox})")

    async def connect(self) -> bool:
        """Connect and verify exchange credentials"""
        try:
            self.status = BrokerStatus.CONNECTING
            await self.exchange.load_markets()
            
            # Verify credentials by fetching balance
            balance = await self.exchange.fetch_balance()
            
            # Use 'USDT' as primary balance indicator for crypto accounts
            usdt_balance = balance.get('USDT', {}).get('free', 0.0)
            usdt_total = balance.get('USDT', {}).get('total', 0.0)
            
            self.account_info = AccountInfo(
                account_id=self.config.account_id or 'default_crypto',
                account_type=self.config.account_type,
                currency="USDT",
                cash_balance=usdt_balance,
                total_equity=usdt_total,
                buying_power=usdt_balance,
                margin_used=0.0,
                margin_available=usdt_balance,
            )
            
            self.status = BrokerStatus.CONNECTED
            self.logger.info(f"Connected to {self.config.broker_name} - Balance: {usdt_balance} USDT")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to {self.config.broker_name}: {e}")
            self.status = BrokerStatus.ERROR
            return False

    async def disconnect(self) -> bool:
        """Disconnect and close CCXT session"""
        try:
            await self.exchange.close()
            self.status = BrokerStatus.DISCONNECTED
            self.logger.info(f"Disconnected from {self.config.broker_name}")
            return True
        except Exception as e:
            self.logger.error(f"Error disconnecting from {self.config.broker_name}: {e}")
            return False

    async def get_account_info(self) -> Optional[AccountInfo]:
        """Fetch latest account balance"""
        if not self.is_connected():
            return None
            
        try:
            balance = await self.exchange.fetch_balance()
            usdt_balance = balance.get('USDT', {}).get('free', 0.0)
            usdt_total = balance.get('USDT', {}).get('total', 0.0)
            
            if self.account_info:
                self.account_info.cash_balance = usdt_balance
                self.account_info.total_equity = usdt_total
                self.account_info.buying_power = usdt_balance
                self.account_info.last_updated = datetime.now()
            
            return self.account_info
        except Exception as e:
            self.logger.error(f"Error fetching account info: {e}")
            return None

    def _convert_symbol_to_ccxt(self, symbol: str) -> str:
        """Convert AAPL or BTCUSDT to BTC/USDT format for CCXT"""
        if "/" not in symbol and len(symbol) > 4:
            if symbol.endswith("USDT"):
                return f"{symbol[:-4]}/USDT"
            elif symbol.endswith("USD"):
                return f"{symbol[:-3]}/USD"
        return symbol

    def _convert_symbol_from_ccxt(self, symbol: str) -> str:
        """Convert BTC/USDT back to internal BTCUSDT"""
        return symbol.replace("/", "")

    async def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Fetch current ticker for symbol"""
        if not self.is_connected():
            return self._market_data_cache.get(symbol)
            
        try:
            ccxt_sym = self._convert_symbol_to_ccxt(symbol)
            ticker = await self.exchange.fetch_ticker(ccxt_sym)
            
            md = MarketData(
                symbol=symbol,
                timestamp=datetime.now(),
                bid=ticker.get('bid', 0.0) or ticker.get('last', 0.0),
                ask=ticker.get('ask', 0.0) or ticker.get('last', 0.0),
                last=ticker.get('last', 0.0) or 0.0,
                bid_size=ticker.get('bidVolume', 0),
                ask_size=ticker.get('askVolume', 0),
                last_size=0,
                open=ticker.get('open', 0.0),
                high=ticker.get('high', 0.0),
                low=ticker.get('low', 0.0),
                close=ticker.get('close', 0.0),
                volume=ticker.get('baseVolume', 0)
            )
            self._market_data_cache[symbol] = md
            return md
            
        except Exception as e:
            self.logger.error(f"Error fetching market data for {symbol}: {e}")
            return self._market_data_cache.get(symbol)

    async def subscribe_market_data(self, symbols: List[str]) -> bool:
        return True
        
    async def unsubscribe_market_data(self, symbols: List[str]) -> bool:
        return True

    async def submit_order(self, order: Order) -> bool:
        """Submit an order to the exchange"""
        if not self.is_connected():
            self.logger.error("Cannot submit order: Broker disconnected")
            return False
            
        if not self.check_rate_limit():
            self.logger.warning(f"Rate limit exceeded for order {order.order_id}")
            return False
            
        self.record_order_submission()
        order.status = OrderStatus.PENDING
        order.submitted_time = datetime.now()
        self.pending_orders[order.order_id] = order
        
        try:
            ccxt_sym = self._convert_symbol_to_ccxt(order.symbol)
            side = 'buy' if order.side == OrderSide.BUY else 'sell'
            type_str = 'market' if order.order_type == OrderType.MARKET else 'limit'
            
            # Format quantity for exchange precision
            market = self.exchange.market(ccxt_sym)
            amount = self.exchange.amount_to_precision(ccxt_sym, order.quantity)
            
            params = {}
            if order.order_type == OrderType.LIMIT:
                price = self.exchange.price_to_precision(ccxt_sym, order.limit_price)
                res = await self.exchange.create_order(ccxt_sym, type_str, side, amount, price, params)
            else:
                res = await self.exchange.create_order(ccxt_sym, type_str, side, amount, None, params)
                
            order.broker_order_id = res['id']
            self.logger.info(f"Order submitted successfully: {order.order_id} -> {res['id']}")
            
            # Since market orders fill immediately, simulate a status check right after
            asyncio.create_task(self._poll_order_status(order))
            return True
            
        except Exception as e:
            self.logger.error(f"Error submitting order {order.order_id}: {e}")
            order.status = OrderStatus.REJECTED
            order.rejection_reason = str(e)
            self._trigger_order_callbacks(order)
            return False

    async def _poll_order_status(self, order: Order):
        """Poll until a market order is closed/filled on CCXT"""
        await asyncio.sleep(1.0)
        await self.get_order_status(order.order_id)

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order"""
        if order_id not in self.pending_orders:
            return False
            
        order = self.pending_orders[order_id]
        if not order.broker_order_id:
            return False
            
        try:
            ccxt_sym = self._convert_symbol_to_ccxt(order.symbol)
            await self.exchange.cancel_order(order.broker_order_id, ccxt_sym)
            order.status = OrderStatus.CANCELLED
            order.cancelled_time = datetime.now()
            self._trigger_order_callbacks(order)
            del self.pending_orders[order_id]
            return True
        except Exception as e:
            self.logger.error(f"Error cancelling order {order_id}: {e}")
            return False

    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Fetch order status from exchange"""
        if order_id not in self.pending_orders:
            return None
            
        order = self.pending_orders[order_id]
        if not order.broker_order_id:
            return order
            
        try:
            ccxt_sym = self._convert_symbol_to_ccxt(order.symbol)
            res = await self.exchange.fetch_order(order.broker_order_id, ccxt_sym)
            
            status = res['status']
            if status == 'closed' and order.status != OrderStatus.FILLED:
                order.status = OrderStatus.FILLED
                fill_price = res.get('average') or res.get('price') or 0.0
                fill_amount = res.get('filled') or float(res.get('amount'))
                
                fill = OrderFill(
                    fill_id=f"FILL_{order.broker_order_id}",
                    timestamp=datetime.now(),
                    price=fill_price,
                    quantity=fill_amount,
                    commission=res.get('fee', {}).get('cost', 0.0)
                )
                order.fills.append(fill)
                order.filled_quantity = fill_amount
                self._trigger_order_callbacks(order)
                
            elif status == 'canceled' and order.status != OrderStatus.CANCELLED:
                order.status = OrderStatus.CANCELLED
                self._trigger_order_callbacks(order)
                
            return order
        except Exception as e:
            self.logger.error(f"Error fetching order status for {order_id}: {e}")
            return order
