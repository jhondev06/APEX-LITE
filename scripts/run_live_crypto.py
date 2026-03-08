#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║           APEX-Lite H4 Live Crypto Trading System            ║
║           Sistema de Trading Breakout Only                   ║
║                                                              ║
║  Modelo: Breakout Only (LightGBM)                           ║
║  Timeframe: H4 (4 horas)                                    ║
║  Símbolos: Suporta Binance e Crypto Native                  ║
║  Estratégia: Baixa frequência, alta probabilidade           ║
╚══════════════════════════════════════════════════════════════╝

Autor: APEX-Lite Team + System Overhaul
Data: 2025-12-28
"""

import os
import sys
import time
import logging
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import signal

import pandas as pd
import yaml
import joblib

# Adicionar diretório raiz ao path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Imports APEX-Lite
from apex_lite.utils.config import load_config
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.execution.crypto_broker import CCXTBroker
from apex_lite.execution.broker_interface import BrokerConfig, AccountType, Order, OrderType, OrderSide
from apex_lite.ingest.ccxt_data_loader import CCXTDataLoader


# ============================================================
# CONFIGURAÇÕES DO SISTEMA
# ============================================================

class LiveConfig:
    """Configurações para operação live."""
    SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    TIMEFRAME = '4h'
    LOOKBACK_CANDLES = 300
    MIN_CONFIDENCE = 0.65
    MAX_TRADES_PER_DAY = 3
    SIGNAL_COOLDOWN_MINUTES = 240  # 4 horas
    CHECK_INTERVAL_SECONDS = 60 * 5  # 5 minutos
    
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
    
    formatter = logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    
    logger = logging.getLogger("APEX-Live-Crypto")
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# ============================================================
# CLASSE PRINCIPAL
# ============================================================

class CryptoLiveTradingSystem:
    """Sistema de trading live Crypto via CCXT"""
    
    def __init__(self):
        self.logger = setup_logging()
        self.config = self._load_config()
        self.apex_config = load_config(str(LiveConfig.CONFIG_PATH))
        
        self.broker: Optional[CCXTBroker] = None
        self.data_loader: Optional[CCXTDataLoader] = None
        
        self.model = None
        self.feature_generator = None
        self.last_signals: Dict[str, datetime] = {}
        self.trades_today: int = 0
        self.last_trade_date: Optional[datetime] = None
        self.running = True
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("="*60)
        self.logger.info("APEX-Lite H4 Live Crypto Trading System")
        self.logger.info("="*60)
    
    def _signal_handler(self, signum, frame):
        self.logger.info("\n🛑 Recebido sinal de parada. Encerrando...")
        self.running = False
    
    def _load_config(self) -> Dict:
        with open(LiveConfig.CONFIG_PATH, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
            
    async def initialize(self) -> bool:
        """Inicializa conexões e ML"""
        self.logger.info("📡 Conectando à Exchange via CCXT...")
        
        # Crypto Broker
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
            return False
            
        self.data_loader = CCXTDataLoader(self.apex_config, exchange_id=broker_config.broker_name)
        
        # Carrega Modelo
        self.logger.info(f"📦 Carregando modelo: {LiveConfig.MODEL_PATH.name}")
        if not LiveConfig.MODEL_PATH.exists():
            self.logger.error("❌ Modelo não encontrado!")
            return False
            
        try:
            self.model = joblib.load(LiveConfig.MODEL_PATH)
            self.feature_generator = TechnicalFeatures(self.apex_config)
            self.logger.info("✓ Feature generator inicializado")
            return True
        except Exception as e:
            self.logger.error(f"Erro carregando modelo: {e}")
            return False

    def can_trade(self, symbol: str) -> bool:
        """Verifica regras de negócio para operar"""
        now = datetime.now()
        if self.last_trade_date is None or self.last_trade_date.date() != now.date():
            self.trades_today = 0
            self.last_trade_date = now
            
        if self.trades_today >= LiveConfig.MAX_TRADES_PER_DAY:
            return False
            
        if symbol in self.last_signals:
            elapsed = (now - self.last_signals[symbol]).total_seconds() / 60
            if elapsed < LiveConfig.SIGNAL_COOLDOWN_MINUTES:
                return False
        return True

    def generate_features(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        try:
            features_df = self.feature_generator.generate_all_features(df)
            features_df = self.feature_generator.clean_features(features_df)
            
            available = [f for f in LiveConfig.BREAKOUT_FEATURES if f in features_df.columns]
            if len(available) < 8:
                self.logger.warning(f"⚠ Poucas features disponíveis: {len(available)}")
                return None
                
            return features_df[available].iloc[[-1]] 
        except Exception as e:
            self.logger.error(f"Erro na geração de features: {e}")
            return None

    def predict(self, features: pd.DataFrame) -> tuple:
        try:
            if hasattr(self.model, 'calibrated_model') and self.model.calibrated_model:
                proba = self.model.calibrated_model.predict_proba(features)[:, 1][0]
            else:
                proba = self.model.model.predict_proba(features)[:, 1][0]
                
            signal_dir = "BUY" if proba > 0.5 else "SELL"
            confidence = proba if proba > 0.5 else (1 - proba)
            return signal_dir, confidence, proba
        except Exception as e:
            return None, 0, 0.5

    async def execute_trade(self, symbol: str, signal_dir: str):
        """Dispara ordem Market baseada no sinal """
        # Spot Market Simulation: Fix USD 20 order per trade for safety out-of-the-box
        trade_amount_usd = 20.0
        
        md = await self.broker.get_market_data(symbol)
        if not md or md.last <= 0:
            self.logger.error(f"Falha de Market Data em {symbol}")
            return
            
        quantity = trade_amount_usd / md.last
        side = OrderSide.BUY if signal_dir == "BUY" else OrderSide.SELL
        
        order = Order(
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity
        )
        
        success = await self.broker.submit_order(order)
        if success:
            self.logger.info(f"💸 Ordem de {signal_dir} em {symbol} ({quantity:.4f}) executada!")
        else:
            self.logger.error(f"Falha na abertura da ordem de {symbol}")

    async def check_symbol(self, symbol: str):
        if not self.can_trade(symbol):
            return
            
        df = await self.data_loader.get_recent_candles(symbol, timeframe=LiveConfig.TIMEFRAME, limit=LiveConfig.LOOKBACK_CANDLES)
        if df is None:
            return
            
        features = self.generate_features(df)
        if features is None:
            return
            
        signal_dir, confidence, proba = self.predict(features)
        if signal_dir is None:
            return
            
        if confidence >= LiveConfig.MIN_CONFIDENCE:
            self.logger.info(f"🎯 SINAL GERADO: {symbol} | Dir: {signal_dir} | Conf: {confidence:.2%}")
            
            # Aqui é efetuada a trava Real/Observacao. 
            # A chamada está ativa sob API.
            await self.execute_trade(symbol, signal_dir)
            
            self.last_signals[symbol] = datetime.now()
            self.trades_today += 1
        else:
            self.logger.debug(f"{symbol}: conf={confidence:.2%} abaixod o limiar")

    async def run_loop(self):
        self.logger.info("\n" + "="*60)
        self.logger.info("🚀 INICIANDO LOOP DE OPERAÇÃO CRYPTO")
        self.logger.info(f"Threshold: {LiveConfig.MIN_CONFIDENCE:.0%} | Max: {LiveConfig.MAX_TRADES_PER_DAY}/dia")
        self.logger.info("============================================================")
        
        last_check = datetime.now()
        while self.running:
            try:
                now = datetime.now()
                # A logica checa cada X minutos. 
                # Ideal é H4 fechado, mas checamos frequentemente se já completou.
                
                for symbol in LiveConfig.SYMBOLS:
                    await self.check_symbol(symbol)
                    
                if (now - last_check).seconds >= 3600:
                    self.logger.info(f"💓 Sistema ativo | Trades hoje: {self.trades_today}")
                    last_check = now
                    
                await asyncio.sleep(LiveConfig.CHECK_INTERVAL_SECONDS)
            except Exception as e:
                self.logger.error(f"Erro no loop principal: {e}")
                await asyncio.sleep(5)
                
        await self.broker.disconnect()
        self.logger.info("✓ Sistema encerrado de forma limpa")

async def main():
    system = CryptoLiveTradingSystem()
    if await system.initialize():
        await system.run_loop()

if __name__ == "__main__":
    asyncio.run(main())
