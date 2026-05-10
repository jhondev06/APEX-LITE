#!/usr/bin/env python3
"""
APEX-Lite H4 Live Crypto Trading System
========================================
Modelo: Breakout Only (LightGBM)
Timeframe: H4 (4 horas)
Exchange: Binance (via CCXT)

Inclui:
  - Risk Manager integrado (daily drawdown, consecutive losses, cooldown)
  - Stop Loss / Take Profit por posicao (baseado em ATR)
  - Position sizing baseado em confianca e volatilidade
  - Tracking de posicoes abertas com saidas automaticas
  - Heartbeat e logging completo

Autor: APEX-Lite Team
"""

import os
import sys
import time
import logging
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import signal as signal_module

import pandas as pd
import numpy as np
import yaml
import joblib

# Adicionar diretorio raiz ao path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Imports APEX-Lite
from apex_lite.utils.config import load_config
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.execution.crypto_broker import CCXTBroker
from apex_lite.execution.broker_interface import (
    BrokerConfig, AccountType, Order, OrderType, OrderSide
)
from apex_lite.ingest.ccxt_data_loader import CCXTDataLoader


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class OpenPosition:
    """Tracks an open position with SL/TP levels."""
    symbol: str
    side: str           # "BUY" or "SELL"
    entry_price: float
    quantity: float
    entry_time: datetime
    stop_loss: float    # absolute price
    take_profit: float  # absolute price
    confidence: float
    atr_at_entry: float

    @property
    def direction(self) -> int:
        return 1 if self.side == "BUY" else -1

    def unrealized_pnl_pct(self, current_price: float) -> float:
        return self.direction * (current_price - self.entry_price) / self.entry_price

    def should_stop_loss(self, current_price: float) -> bool:
        if self.side == "BUY":
            return current_price <= self.stop_loss
        return current_price >= self.stop_loss

    def should_take_profit(self, current_price: float) -> bool:
        if self.side == "BUY":
            return current_price >= self.take_profit
        return current_price <= self.take_profit

    def holding_hours(self) -> float:
        return (datetime.now() - self.entry_time).total_seconds() / 3600


# ============================================================
# CONFIGURACOES
# ============================================================

class LiveConfig:
    """Configuracoes para operacao live."""
    SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    TIMEFRAME = '4h'
    LOOKBACK_CANDLES = 300
    CHECK_INTERVAL_SECONDS = 60 * 5   # 5 minutos

    # --- Signal thresholds ---
    MIN_CONFIDENCE = 0.65
    MAX_TRADES_PER_DAY = 3
    SIGNAL_COOLDOWN_MINUTES = 240     # 4 horas entre sinais no mesmo par

    # --- Risk Management ---
    RISK_PER_TRADE_PCT = 0.01         # 1% do portfolio por trade
    MAX_PORTFOLIO_RISK_PCT = 0.05     # 5% max daily drawdown -> para tudo
    MAX_CONSECUTIVE_LOSSES = 4        # apos 4 perdas seguidas -> cooldown
    COOLDOWN_AFTER_LOSSES_HOURS = 6   # 6h de cooldown
    MAX_OPEN_POSITIONS = 3            # maximo de posicoes simultaneas
    MAX_POSITION_HOLDING_HOURS = 48   # fechar apos 48h independente

    # --- Stop Loss / Take Profit (em multiplos de ATR) ---
    SL_ATR_MULTIPLIER = 1.5           # SL = 1.5 x ATR
    TP_ATR_MULTIPLIER = 2.5           # TP = 2.5 x ATR (risk:reward ~1:1.67)

    # --- Position sizing ---
    MIN_TRADE_USD = 15.0              # minimo por trade
    MAX_TRADE_USD = 200.0             # maximo por trade

    # --- Features ---
    BREAKOUT_FEATURES = [
        'rsi_14', 'momentum_10', 'return_1', 'return_5',
        'atr_ratio', 'bb_width', 'volatility_20',
        'bb_position', 'squeeze_score',
        'volume_ratio_20', 'vwap_ratio',
    ]

    MODEL_PATH = ROOT_DIR / "artifacts" / "breakout_only_h4.joblib"
    CONFIG_PATH = ROOT_DIR / "config.yaml"
    LOG_DIR = ROOT_DIR / "logs"


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> logging.Logger:
    LiveConfig.LOG_DIR.mkdir(exist_ok=True)
    log_file = LiveConfig.LOG_DIR / f"live_crypto_h4_{datetime.now().strftime('%Y%m%d')}.log"

    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    logger = logging.getLogger("APEX-Live-Crypto")
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers on re-init
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


# ============================================================
# SISTEMA PRINCIPAL
# ============================================================

class CryptoLiveTradingSystem:
    """Sistema de trading live Crypto via CCXT com risk management integrado."""

    def __init__(self):
        self.logger = setup_logging()
        self.config = self._load_config()
        self.apex_config = load_config(str(LiveConfig.CONFIG_PATH))

        # Broker & data
        self.broker: Optional[CCXTBroker] = None
        self.data_loader: Optional[CCXTDataLoader] = None

        # ML
        self.model = None
        self.feature_generator = None

        # --- Risk state ---
        self.open_positions: Dict[str, OpenPosition] = {}
        self.daily_pnl: float = 0.0
        self.consecutive_losses: int = 0
        self.trades_today: int = 0
        self.last_trade_date: Optional[datetime] = None
        self.last_signals: Dict[str, datetime] = {}
        self.cooldown_until: Optional[datetime] = None
        self.portfolio_balance: float = 0.0    # Set after broker connect
        self.initial_daily_balance: float = 0.0

        # Control
        self.running = True
        signal_module.signal(signal_module.SIGINT, self._signal_handler)
        signal_module.signal(signal_module.SIGTERM, self._signal_handler)

        self.logger.info("=" * 60)
        self.logger.info("APEX-Lite H4 Live Crypto Trading System")
        self.logger.info("=" * 60)

    def _signal_handler(self, signum, frame):
        self.logger.info("Recebido sinal de parada. Encerrando...")
        self.running = False

    def _load_config(self) -> Dict:
        with open(LiveConfig.CONFIG_PATH, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    async def initialize(self) -> bool:
        """Inicializa broker, data loader e modelo."""
        self.logger.info("Conectando a Exchange via CCXT...")

        crypto_config = self.config.get('crypto', {})
        broker_config = BrokerConfig(
            broker_name=crypto_config.get('exchange', 'binance'),
            api_key=crypto_config.get('api_key', ''),
            api_secret=crypto_config.get('api_secret', ''),
            sandbox=crypto_config.get('sandbox', False),
            account_type=AccountType.CASH,
            default_slippage=0.001
        )

        self.broker = CCXTBroker(broker_config)
        verified = await self.broker.connect()
        if not verified:
            self.logger.error("Falha na conexao com a exchange!")
            return False

        # Get initial balance
        account = await self.broker.get_account_info()
        if account:
            self.portfolio_balance = account.total_equity
            self.initial_daily_balance = account.total_equity
            self.logger.info(f"Balance: {self.portfolio_balance:.2f} USDT")
        else:
            self.logger.error("Nao foi possivel obter balance da conta")
            return False

        self.data_loader = CCXTDataLoader(
            self.apex_config,
            exchange_id=broker_config.broker_name
        )

        # Carregar modelo
        self.logger.info(f"Carregando modelo: {LiveConfig.MODEL_PATH.name}")
        if not LiveConfig.MODEL_PATH.exists():
            self.logger.error(f"Modelo nao encontrado: {LiveConfig.MODEL_PATH}")
            return False

        try:
            self.model = joblib.load(LiveConfig.MODEL_PATH)
            self.feature_generator = TechnicalFeatures(self.apex_config)
            self.logger.info("Modelo e feature generator inicializados")
            return True
        except Exception as e:
            self.logger.error(f"Erro carregando modelo: {e}")
            return False

    # ------------------------------------------------------------------
    # Risk Management
    # ------------------------------------------------------------------

    def _reset_daily_counters(self):
        """Reset contadores diarios se mudou o dia."""
        now = datetime.now()
        if self.last_trade_date is None or self.last_trade_date.date() != now.date():
            self.logger.info(f"Novo dia de trading. PnL dia anterior: {self.daily_pnl:.2f} USDT")
            self.trades_today = 0
            self.daily_pnl = 0.0
            self.last_trade_date = now
            self.initial_daily_balance = self.portfolio_balance

    def _is_in_cooldown(self) -> bool:
        if self.cooldown_until and datetime.now() < self.cooldown_until:
            return True
        if self.cooldown_until and datetime.now() >= self.cooldown_until:
            self.cooldown_until = None
            self.consecutive_losses = 0
            self.logger.info("Cooldown encerrado. Retomando operacoes.")
        return False

    def _check_daily_drawdown(self) -> bool:
        """Retorna True se drawdown diario excedeu o limite."""
        if self.initial_daily_balance <= 0:
            return False
        dd_pct = abs(self.daily_pnl) / self.initial_daily_balance
        return self.daily_pnl < 0 and dd_pct >= LiveConfig.MAX_PORTFOLIO_RISK_PCT

    def can_open_new_position(self, symbol: str) -> Tuple[bool, str]:
        """Verifica todas as regras de risco antes de abrir posicao."""
        self._reset_daily_counters()

        if self._is_in_cooldown():
            return False, f"Em cooldown ate {self.cooldown_until}"

        if self._check_daily_drawdown():
            return False, f"Drawdown diario excedido: {self.daily_pnl:.2f}"

        if self.trades_today >= LiveConfig.MAX_TRADES_PER_DAY:
            return False, f"Limite diario de trades atingido ({self.trades_today})"

        if len(self.open_positions) >= LiveConfig.MAX_OPEN_POSITIONS:
            return False, f"Max posicoes abertas ({len(self.open_positions)})"

        if symbol in self.open_positions:
            return False, f"Ja existe posicao aberta em {symbol}"

        # Cooldown por simbolo
        if symbol in self.last_signals:
            elapsed = (datetime.now() - self.last_signals[symbol]).total_seconds() / 60
            if elapsed < LiveConfig.SIGNAL_COOLDOWN_MINUTES:
                return False, f"Cooldown de {symbol}: {elapsed:.0f}/{LiveConfig.SIGNAL_COOLDOWN_MINUTES}min"

        if self.consecutive_losses >= LiveConfig.MAX_CONSECUTIVE_LOSSES:
            self.cooldown_until = datetime.now() + timedelta(
                hours=LiveConfig.COOLDOWN_AFTER_LOSSES_HOURS
            )
            return False, f"Consecutive losses ({self.consecutive_losses}). Cooldown ativado."

        return True, "OK"

    def _record_trade_result(self, pnl: float, symbol: str):
        """Registra resultado de um trade fechado."""
        self.daily_pnl += pnl
        if pnl < 0:
            self.consecutive_losses += 1
            self.logger.warning(
                f"LOSS: {symbol} PnL={pnl:.2f} | Consecutive losses: {self.consecutive_losses}"
            )
        else:
            self.consecutive_losses = 0
            self.logger.info(f"WIN: {symbol} PnL={pnl:.2f}")

        self.logger.info(
            f"Daily PnL: {self.daily_pnl:.2f} | Balance: {self.portfolio_balance:.2f}"
        )

    # ------------------------------------------------------------------
    # Position Sizing
    # ------------------------------------------------------------------

    def calculate_position_size(self, confidence: float, atr: float,
                                current_price: float) -> float:
        """Calcula tamanho da posicao em USD baseado no risco.
        
        Usa: risk_per_trade / (SL em % do preco) * confidence_scaling
        """
        if current_price <= 0 or atr <= 0:
            return LiveConfig.MIN_TRADE_USD

        # SL distance in price
        sl_distance = atr * LiveConfig.SL_ATR_MULTIPLIER
        sl_pct = sl_distance / current_price

        # Risk in USD
        risk_usd = self.portfolio_balance * LiveConfig.RISK_PER_TRADE_PCT

        # Position size = risk / sl_pct
        position_usd = risk_usd / max(sl_pct, 0.001)

        # Scale by confidence (0.65 -> 1.0x, 1.0 -> 1.5x)
        confidence_scale = 0.5 + confidence  # range: ~1.15 to ~1.5
        position_usd *= confidence_scale

        # Clamp
        position_usd = max(LiveConfig.MIN_TRADE_USD,
                          min(position_usd, LiveConfig.MAX_TRADE_USD))

        return position_usd

    # ------------------------------------------------------------------
    # Feature Generation & Prediction
    # ------------------------------------------------------------------

    def generate_features(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Gera features e retorna ultima linha."""
        try:
            features_df = self.feature_generator.generate_all_features(df)
            features_df = self.feature_generator.clean_features(features_df)

            available = [f for f in LiveConfig.BREAKOUT_FEATURES if f in features_df.columns]
            if len(available) < 8:
                self.logger.warning(f"Poucas features disponiveis: {len(available)}")
                return None

            return features_df[available].iloc[[-1]]
        except Exception as e:
            self.logger.error(f"Erro na geracao de features: {e}")
            return None

    def predict(self, features: pd.DataFrame) -> Tuple[Optional[str], float, float]:
        """Gera predicao a partir das features."""
        try:
            if hasattr(self.model, 'calibrated_model') and self.model.calibrated_model:
                proba = self.model.calibrated_model.predict_proba(features)[:, 1][0]
            else:
                proba = self.model.model.predict_proba(features)[:, 1][0]

            signal_dir = "BUY" if proba > 0.5 else "SELL"
            confidence = proba if proba > 0.5 else (1 - proba)
            return signal_dir, confidence, proba
        except Exception as e:
            self.logger.error(f"Erro na predicao: {e}")
            return None, 0.0, 0.5

    def calculate_atr(self, df: pd.DataFrame, window: int = 14) -> float:
        """Calcula ATR da ultima candle."""
        try:
            high = df['high']
            low = df['low']
            close = df['close']

            tr1 = high - low
            tr2 = (high - close.shift(1)).abs()
            tr3 = (low - close.shift(1)).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(window=window).mean()
            return float(atr.iloc[-1])
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Trade Execution
    # ------------------------------------------------------------------

    async def open_trade(self, symbol: str, signal_dir: str,
                         confidence: float, current_price: float,
                         atr: float):
        """Abre uma posicao com SL/TP definidos."""
        # Position size
        trade_usd = self.calculate_position_size(confidence, atr, current_price)
        quantity = trade_usd / current_price

        # Calculate SL/TP
        sl_distance = atr * LiveConfig.SL_ATR_MULTIPLIER
        tp_distance = atr * LiveConfig.TP_ATR_MULTIPLIER

        if signal_dir == "BUY":
            stop_loss = current_price - sl_distance
            take_profit = current_price + tp_distance
        else:
            stop_loss = current_price + sl_distance
            take_profit = current_price - tp_distance

        # Submit order
        side = OrderSide.BUY if signal_dir == "BUY" else OrderSide.SELL
        order = Order(
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity
        )

        success = await self.broker.submit_order(order)
        if not success:
            self.logger.error(f"Falha ao abrir posicao em {symbol}")
            return

        # Track position
        position = OpenPosition(
            symbol=symbol,
            side=signal_dir,
            entry_price=current_price,
            quantity=quantity,
            entry_time=datetime.now(),
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            atr_at_entry=atr,
        )
        self.open_positions[symbol] = position
        self.last_signals[symbol] = datetime.now()
        self.trades_today += 1

        self.logger.info(
            f"OPEN {signal_dir} {symbol} | "
            f"Qty: {quantity:.6f} | Price: {current_price:.2f} | "
            f"SL: {stop_loss:.2f} | TP: {take_profit:.2f} | "
            f"Size: ${trade_usd:.2f} | Conf: {confidence:.2%}"
        )

    async def close_trade(self, symbol: str, reason: str,
                          current_price: float):
        """Fecha uma posicao aberta."""
        if symbol not in self.open_positions:
            return

        pos = self.open_positions[symbol]

        # Close order (opposite side)
        close_side = OrderSide.SELL if pos.side == "BUY" else OrderSide.BUY
        order = Order(
            symbol=symbol,
            side=close_side,
            order_type=OrderType.MARKET,
            quantity=pos.quantity
        )

        success = await self.broker.submit_order(order)
        if not success:
            self.logger.error(f"Falha ao fechar posicao de {symbol}")
            return

        # Calculate PnL
        pnl_pct = pos.unrealized_pnl_pct(current_price)
        pnl_usd = pnl_pct * pos.quantity * pos.entry_price

        # Update balance
        self.portfolio_balance += pnl_usd
        self._record_trade_result(pnl_usd, symbol)

        self.logger.info(
            f"CLOSE {pos.side} {symbol} | Reason: {reason} | "
            f"Entry: {pos.entry_price:.2f} -> Exit: {current_price:.2f} | "
            f"PnL: {pnl_pct:+.2%} ({pnl_usd:+.2f} USDT) | "
            f"Holding: {pos.holding_hours():.1f}h"
        )

        del self.open_positions[symbol]

    # ------------------------------------------------------------------
    # Position Monitoring
    # ------------------------------------------------------------------

    async def monitor_open_positions(self):
        """Verifica SL/TP/tempo de todas as posicoes abertas."""
        symbols_to_close: List[Tuple[str, str, float]] = []

        for symbol, pos in self.open_positions.items():
            try:
                md = await self.broker.get_market_data(symbol)
                if not md or md.last <= 0:
                    continue

                current_price = md.last

                # Stop Loss
                if pos.should_stop_loss(current_price):
                    symbols_to_close.append((symbol, "STOP_LOSS", current_price))
                    continue

                # Take Profit
                if pos.should_take_profit(current_price):
                    symbols_to_close.append((symbol, "TAKE_PROFIT", current_price))
                    continue

                # Time exit
                if pos.holding_hours() > LiveConfig.MAX_POSITION_HOLDING_HOURS:
                    symbols_to_close.append((symbol, "TIME_EXIT", current_price))
                    continue

                # Emergency daily drawdown
                if self._check_daily_drawdown():
                    symbols_to_close.append((symbol, "DAILY_DD_LIMIT", current_price))

            except Exception as e:
                self.logger.error(f"Erro monitorando {symbol}: {e}")

        # Close positions outside the loop
        for symbol, reason, price in symbols_to_close:
            await self.close_trade(symbol, reason, price)

    # ------------------------------------------------------------------
    # Signal Processing
    # ------------------------------------------------------------------

    async def check_symbol(self, symbol: str):
        """Verifica sinal para um par e abre posicao se aprovado."""
        can_trade, reason = self.can_open_new_position(symbol)
        if not can_trade:
            return

        # Fetch candles
        df = await self.data_loader.get_recent_candles(
            symbol,
            timeframe=LiveConfig.TIMEFRAME,
            limit=LiveConfig.LOOKBACK_CANDLES
        )
        if df is None or len(df) < 50:
            return

        # Generate features
        features = self.generate_features(df)
        if features is None:
            return

        # Predict
        signal_dir, confidence, proba = self.predict(features)
        if signal_dir is None:
            return

        # Check confidence threshold
        if confidence < LiveConfig.MIN_CONFIDENCE:
            self.logger.debug(f"{symbol}: conf={confidence:.2%} < threshold")
            return

        # Get current price and ATR
        md = await self.broker.get_market_data(symbol)
        if not md or md.last <= 0:
            return

        atr = self.calculate_atr(df)
        if atr <= 0:
            self.logger.warning(f"{symbol}: ATR invalido, pulando sinal")
            return

        self.logger.info(
            f"SINAL: {symbol} | Dir: {signal_dir} | Conf: {confidence:.2%} | "
            f"ATR: {atr:.4f} | Price: {md.last:.2f}"
        )

        await self.open_trade(symbol, signal_dir, confidence, md.last, atr)

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    async def run_loop(self):
        self.logger.info("=" * 60)
        self.logger.info("INICIANDO LOOP DE OPERACAO CRYPTO")
        self.logger.info(
            f"Symbols: {LiveConfig.SYMBOLS} | "
            f"Threshold: {LiveConfig.MIN_CONFIDENCE:.0%} | "
            f"Max trades/dia: {LiveConfig.MAX_TRADES_PER_DAY} | "
            f"Max posicoes: {LiveConfig.MAX_OPEN_POSITIONS}"
        )
        self.logger.info(
            f"Risk/trade: {LiveConfig.RISK_PER_TRADE_PCT:.1%} | "
            f"SL: {LiveConfig.SL_ATR_MULTIPLIER}xATR | "
            f"TP: {LiveConfig.TP_ATR_MULTIPLIER}xATR | "
            f"Max DD: {LiveConfig.MAX_PORTFOLIO_RISK_PCT:.1%}"
        )
        self.logger.info("=" * 60)

        last_heartbeat = datetime.now()

        while self.running:
            try:
                # 1. Monitor open positions (SL/TP/time)
                if self.open_positions:
                    await self.monitor_open_positions()

                # 2. Check for new signals
                for symbol in LiveConfig.SYMBOLS:
                    await self.check_symbol(symbol)

                # 3. Heartbeat
                now = datetime.now()
                if (now - last_heartbeat).total_seconds() >= 3600:
                    account = await self.broker.get_account_info()
                    if account:
                        self.portfolio_balance = account.total_equity

                    pos_summary = ", ".join(
                        f"{s}({p.side})" for s, p in self.open_positions.items()
                    ) or "nenhuma"

                    self.logger.info(
                        f"HEARTBEAT | Balance: {self.portfolio_balance:.2f} | "
                        f"Trades hoje: {self.trades_today} | "
                        f"Daily PnL: {self.daily_pnl:+.2f} | "
                        f"Consecutive losses: {self.consecutive_losses} | "
                        f"Posicoes: {pos_summary}"
                    )
                    last_heartbeat = now

                await asyncio.sleep(LiveConfig.CHECK_INTERVAL_SECONDS)

            except Exception as e:
                self.logger.error(f"Erro no loop principal: {e}", exc_info=True)
                await asyncio.sleep(30)

        # Shutdown: close all open positions
        self.logger.info("Encerrando: fechando posicoes abertas...")
        for symbol in list(self.open_positions.keys()):
            md = await self.broker.get_market_data(symbol)
            price = md.last if md and md.last > 0 else 0
            if price > 0:
                await self.close_trade(symbol, "SHUTDOWN", price)

        await self.broker.disconnect()
        self.logger.info("Sistema encerrado de forma limpa.")


# ============================================================

async def main():
    system = CryptoLiveTradingSystem()
    if await system.initialize():
        await system.run_loop()

if __name__ == "__main__":
    asyncio.run(main())
