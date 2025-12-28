#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║           APEX-Lite H4 Live Trading System                   ║
║           Sistema de Trading Breakout Only                   ║
║                                                              ║
║  Modelo: Breakout Only (LightGBM)                           ║
║  Timeframe: H4 (4 horas)                                    ║
║  Símbolos: EURUSD, BTCUSD, USDJPY                           ║
║  Estratégia: Baixa frequência, alta probabilidade           ║
╚══════════════════════════════════════════════════════════════╝

INSTRUÇÕES PARA INICIAR:
========================

1. REQUISITOS:
   - MetaTrader 5 aberto e logado
   - Modelo treinado em: artifacts/breakout_only_h4.joblib
   - Config correto em: config.yaml

2. COMO EXECUTAR:
   cd C:/Users/JHON-PC/Desktop/APEX
   python scripts/run_live_h4.py

3. PARÂMETROS IMPORTANTES:
   - min_confidence: 0.65 (sinais com prob > 65%)
   - max_trades_per_day: 3
   - cooldown: 4 horas entre sinais

4. FEATURES UTILIZADAS (11 Breakout features):
   - rsi_14, momentum_10, return_1, return_5
   - atr_ratio, bb_width, volatility_20
   - bb_position, squeeze_score
   - volume_ratio_20, vwap_ratio

Autor: APEX-Lite Team
Data: 2025-12-28
"""

import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import signal

import pandas as pd
import numpy as np
import yaml
import joblib

# Adicionar diretório raiz ao path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Imports APEX-Lite
try:
    import MetaTrader5 as mt5
except ImportError:
    print("❌ MetaTrader5 não instalado. Execute: pip install MetaTrader5")
    sys.exit(1)

from apex_lite.utils.config import load_config
from apex_lite.features.technical_features import TechnicalFeatures


# ============================================================
# CONFIGURAÇÕES DO SISTEMA
# ============================================================

class LiveConfig:
    """Configurações para operação live."""
    
    # Símbolos para operar
    SYMBOLS = ["EURUSD", "BTCUSD", "USDJPY"]
    
    # Timeframe
    TIMEFRAME = mt5.TIMEFRAME_H4
    TIMEFRAME_NAME = "H4"
    
    # Candles necessários para features
    LOOKBACK_CANDLES = 300
    
    # Threshold de confiança para sinais
    MIN_CONFIDENCE = 0.65
    
    # Máximo de trades por dia
    MAX_TRADES_PER_DAY = 3
    
    # Cooldown entre sinais (minutos)
    SIGNAL_COOLDOWN_MINUTES = 240  # 4 horas
    
    # Intervalo de verificação (segundos)
    CHECK_INTERVAL_SECONDS = 60  # 1 minuto
    
    # Features do Breakout Expert (ORDEM IMPORTANTE)
    BREAKOUT_FEATURES = [
        'rsi_14', 'momentum_10', 'return_1', 'return_5',
        'atr_ratio', 'bb_width', 'volatility_20',
        'bb_position', 'squeeze_score',
        'volume_ratio_20', 'vwap_ratio',
    ]
    
    # Paths
    MODEL_PATH = ROOT_DIR / "artifacts" / "breakout_only_h4.joblib"
    CONFIG_PATH = ROOT_DIR / "config.yaml"
    LOG_DIR = ROOT_DIR / "logs"


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> logging.Logger:
    """Configura logging para operação live."""
    LiveConfig.LOG_DIR.mkdir(exist_ok=True)
    
    log_file = LiveConfig.LOG_DIR / f"live_h4_{datetime.now().strftime('%Y%m%d')}.log"
    
    # Formato detalhado
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    
    # Logger
    logger = logging.getLogger("APEX-Live")
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


# ============================================================
# CLASSE PRINCIPAL
# ============================================================

class LiveTradingSystem:
    """
    Sistema de trading live usando Breakout Only.
    
    Fluxo:
    1. Conecta ao MT5
    2. Carrega modelo treinado
    3. A cada candle H4:
       - Baixa dados recentes
       - Gera features
       - Faz previsão
       - Gera sinal se prob > threshold
    """
    
    def __init__(self):
        self.logger = setup_logging()
        self.config = self._load_config()
        
        # Estado
        self.model = None
        self.feature_generator = None
        self.last_signals: Dict[str, datetime] = {}
        self.trades_today: int = 0
        self.last_trade_date: Optional[datetime] = None
        self.running = True
        
        # Signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("="*60)
        self.logger.info("APEX-Lite H4 Live Trading System")
        self.logger.info("="*60)
    
    def _signal_handler(self, signum, frame):
        """Handler para CTRL+C."""
        self.logger.info("\n🛑 Recebido sinal de parada. Encerrando...")
        self.running = False
    
    def _load_config(self) -> Dict:
        """Carrega configuração."""
        with open(LiveConfig.CONFIG_PATH, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def connect_mt5(self) -> bool:
        """Conecta ao MetaTrader 5."""
        self.logger.info("📡 Conectando ao MetaTrader 5...")
        
        mt5_config = self.config.get('mt5', {})
        login = mt5_config.get('login')
        password = mt5_config.get('password')
        server = mt5_config.get('server')
        
        # Inicializar
        if not mt5.initialize():
            self.logger.error(f"❌ Falha ao inicializar MT5: {mt5.last_error()}")
            return False
        
        # Login
        if not mt5.login(login, password=password, server=server):
            self.logger.error(f"❌ Falha no login: {mt5.last_error()}")
            mt5.shutdown()
            return False
        
        # Info da conta
        account = mt5.account_info()
        self.logger.info(f"✓ Conectado: {account.login} ({server})")
        self.logger.info(f"  Balance: {account.balance:.2f} {account.currency}")
        self.logger.info(f"  Leverage: 1:{account.leverage}")
        
        return True
    
    def load_model(self) -> bool:
        """Carrega modelo treinado."""
        self.logger.info(f"📦 Carregando modelo: {LiveConfig.MODEL_PATH.name}")
        
        if not LiveConfig.MODEL_PATH.exists():
            self.logger.error(f"❌ Modelo não encontrado: {LiveConfig.MODEL_PATH}")
            self.logger.error("   Execute primeiro: python scripts/train_breakout_only.py")
            return False
        
        try:
            self.model = joblib.load(LiveConfig.MODEL_PATH)
            self.logger.info("✓ Modelo carregado com sucesso")
            
            # Inicializar gerador de features
            apex_config = load_config(str(LiveConfig.CONFIG_PATH))
            self.feature_generator = TechnicalFeatures(apex_config)
            self.logger.info("✓ Feature generator inicializado")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Erro ao carregar modelo: {e}")
            return False
    
    def get_candles(self, symbol: str, count: int = None) -> Optional[pd.DataFrame]:
        """Baixa candles recentes do MT5."""
        if count is None:
            count = LiveConfig.LOOKBACK_CANDLES
        
        rates = mt5.copy_rates_from_pos(symbol, LiveConfig.TIMEFRAME, 0, count)
        
        if rates is None or len(rates) == 0:
            self.logger.warning(f"⚠ Sem dados para {symbol}")
            return None
        
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
        df = df.rename(columns={
            'open': 'open', 'high': 'high', 'low': 'low',
            'close': 'close', 'tick_volume': 'volume'
        })
        
        return df
    
    def generate_features(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Gera features para previsão."""
        try:
            # Gerar todas as features
            features_df = self.feature_generator.generate_all_features(df)
            features_df = self.feature_generator.clean_features(features_df)
            
            # Filtrar apenas features do Breakout
            available = [f for f in LiveConfig.BREAKOUT_FEATURES if f in features_df.columns]
            
            if len(available) < 8:  # Mínimo de features
                self.logger.warning(f"⚠ Poucas features disponíveis: {len(available)}")
                return None
            
            return features_df[available].iloc[[-1]]  # Última linha
            
        except Exception as e:
            self.logger.error(f"❌ Erro ao gerar features: {e}")
            return None
    
    def predict(self, features: pd.DataFrame) -> tuple:
        """Faz previsão com o modelo."""
        try:
            # Usar modelo calibrado se disponível
            if hasattr(self.model, 'calibrated_model') and self.model.calibrated_model:
                proba = self.model.calibrated_model.predict_proba(features)[:, 1][0]
            else:
                proba = self.model.model.predict_proba(features)[:, 1][0]
            
            signal = "BUY" if proba > 0.5 else "SELL"
            confidence = proba if proba > 0.5 else (1 - proba)
            
            return signal, confidence, proba
            
        except Exception as e:
            self.logger.error(f"❌ Erro na previsão: {e}")
            return None, 0, 0.5
    
    def can_trade(self, symbol: str) -> bool:
        """Verifica se pode operar."""
        now = datetime.now()
        
        # Reset contador diário
        if self.last_trade_date is None or self.last_trade_date.date() != now.date():
            self.trades_today = 0
            self.last_trade_date = now
        
        # Limite diário
        if self.trades_today >= LiveConfig.MAX_TRADES_PER_DAY:
            return False
        
        # Cooldown por símbolo
        if symbol in self.last_signals:
            elapsed = (now - self.last_signals[symbol]).total_seconds() / 60
            if elapsed < LiveConfig.SIGNAL_COOLDOWN_MINUTES:
                return False
        
        return True
    
    def process_signal(self, symbol: str, signal: str, confidence: float, proba: float):
        """Processa sinal gerado."""
        now = datetime.now()
        
        # Log do sinal
        self.logger.info("="*50)
        self.logger.info(f"🎯 SINAL GERADO: {symbol}")
        self.logger.info(f"   Direção: {signal}")
        self.logger.info(f"   Confiança: {confidence:.2%}")
        self.logger.info(f"   Probabilidade: {proba:.4f}")
        self.logger.info(f"   Timestamp: {now.strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("="*50)
        
        # Atualizar estado
        self.last_signals[symbol] = now
        self.trades_today += 1
        
        # TODO: Implementar execução de ordem
        # Por enquanto, apenas log
        self.logger.info("📋 Sinal registrado (modo observação)")
    
    def check_symbol(self, symbol: str):
        """Verifica um símbolo e gera sinal se aplicável."""
        # Verificar se pode operar
        if not self.can_trade(symbol):
            return
        
        # Baixar dados
        df = self.get_candles(symbol)
        if df is None:
            return
        
        # Gerar features
        features = self.generate_features(df)
        if features is None:
            return
        
        # Fazer previsão
        signal, confidence, proba = self.predict(features)
        if signal is None:
            return
        
        # Verificar threshold
        if confidence >= LiveConfig.MIN_CONFIDENCE:
            self.process_signal(symbol, signal, confidence, proba)
        else:
            self.logger.debug(f"{symbol}: conf={confidence:.2%} < threshold")
    
    def run_loop(self):
        """Loop principal de operação."""
        self.logger.info("\n" + "="*60)
        self.logger.info("🚀 INICIANDO LOOP DE OPERAÇÃO")
        self.logger.info("="*60)
        self.logger.info(f"Símbolos: {', '.join(LiveConfig.SYMBOLS)}")
        self.logger.info(f"Intervalo: {LiveConfig.CHECK_INTERVAL_SECONDS}s")
        self.logger.info(f"Threshold: {LiveConfig.MIN_CONFIDENCE:.0%}")
        self.logger.info(f"Max trades/dia: {LiveConfig.MAX_TRADES_PER_DAY}")
        self.logger.info("="*60)
        self.logger.info("Pressione CTRL+C para encerrar\n")
        
        last_check = datetime.now()
        
        while self.running:
            try:
                now = datetime.now()
                
                # Verificar cada símbolo
                for symbol in LiveConfig.SYMBOLS:
                    self.check_symbol(symbol)
                
                # Log periódico
                if (now - last_check).seconds >= 300:  # A cada 5 min
                    self.logger.info(f"💓 Sistema ativo | Trades hoje: {self.trades_today}")
                    last_check = now
                
                # Aguardar próximo ciclo
                time.sleep(LiveConfig.CHECK_INTERVAL_SECONDS)
                
            except Exception as e:
                self.logger.error(f"❌ Erro no loop: {e}")
                time.sleep(5)
        
        self.shutdown()
    
    def shutdown(self):
        """Encerra o sistema."""
        self.logger.info("\n" + "="*60)
        self.logger.info("🛑 ENCERRANDO SISTEMA")
        self.logger.info("="*60)
        
        mt5.shutdown()
        self.logger.info("✓ MT5 desconectado")
        self.logger.info("✓ Sistema encerrado com sucesso")
    
    def run(self) -> bool:
        """Executa o sistema."""
        # Validar pré-requisitos
        if not self.connect_mt5():
            return False
        
        if not self.load_model():
            mt5.shutdown()
            return False
        
        # Iniciar loop
        self.run_loop()
        return True


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def print_banner():
    """Exibe banner inicial."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║           APEX-Lite H4 Live Trading System                   ║
║           Breakout Only - Alta Probabilidade                 ║
╚══════════════════════════════════════════════════════════════╝
    """)


def check_prerequisites() -> bool:
    """Verifica pré-requisitos."""
    errors = []
    
    # Verificar modelo
    if not LiveConfig.MODEL_PATH.exists():
        errors.append(f"Modelo não encontrado: {LiveConfig.MODEL_PATH}")
    
    # Verificar config
    if not LiveConfig.CONFIG_PATH.exists():
        errors.append(f"Config não encontrado: {LiveConfig.CONFIG_PATH}")
    
    if errors:
        print("❌ Pré-requisitos não atendidos:")
        for e in errors:
            print(f"   • {e}")
        return False
    
    return True


def main():
    """Função principal."""
    print_banner()
    
    if not check_prerequisites():
        print("\n💡 Execute primeiro:")
        print("   python scripts/train_breakout_only.py")
        sys.exit(1)
    
    system = LiveTradingSystem()
    success = system.run()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
