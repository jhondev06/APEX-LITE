#!/usr/bin/env python3
"""
MT5 H4 Data Downloader for APEX-Lite

Módulo especializado para download de dados históricos em timeframe H4 (4 horas).
Otimizado para estratégias de baixa frequência com alta probabilidade.

Autor: APEX-Lite Team
Data: 2025-12-24
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple
import yaml
import logging

from ..utils import setup_logger


class MT5H4Downloader:
    """
    Downloader especializado para dados H4 do MetaTrader 5.
    
    Características:
    - Download de múltiplos anos de histórico
    - Salvamento em formato Parquet para performance
    - Validação de dados e tratamento de gaps
    - Suporte a múltiplos símbolos (Forex e Crypto)
    """
    
    # Mapeamento de timeframes para constantes MT5
    TIMEFRAME_MAP = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
        "1w": mt5.TIMEFRAME_W1,
        "1M": mt5.TIMEFRAME_MN1,
    }
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Inicializa o downloader.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logger(f"{__name__}.MT5H4Downloader")
        self.config_path = config_path
        self.config = self._load_config()
        self.connected = False
        
        # Diretório para dados MT5
        self.data_dir = Path(self.config.get('data', {}).get('data_path', 'data')) / "mt5"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"MT5H4Downloader inicializado. Data dir: {self.data_dir}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Carrega configuração do arquivo YAML."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            self.logger.error(f"Erro ao carregar config: {e}")
            return {}
    
    def connect(self) -> bool:
        """
        Conecta ao terminal MT5 usando credenciais do config.
        
        Returns:
            True se conectou com sucesso
        """
        mt5_config = self.config.get('mt5', {})
        
        login = mt5_config.get('login')
        password = mt5_config.get('password')
        server = mt5_config.get('server')
        path = mt5_config.get('path') or None
        
        self.logger.info(f"Conectando ao MT5 (Login: {login}, Server: {server})...")
        
        try:
            # Inicializar MT5
            init_kwargs = {}
            if path:
                init_kwargs['path'] = path
            if login:
                init_kwargs['login'] = int(login)
            if password:
                init_kwargs['password'] = password
            if server:
                init_kwargs['server'] = server
            
            if not mt5.initialize(**init_kwargs):
                error = mt5.last_error()
                self.logger.error(f"Falha ao inicializar MT5: {error}")
                return False
            
            # Verificar conexão
            terminal_info = mt5.terminal_info()
            if not terminal_info:
                self.logger.error("Não foi possível obter info do terminal")
                return False
            
            account_info = mt5.account_info()
            if account_info:
                self.logger.info(f"✓ Conectado ao MT5: {terminal_info.name}")
                self.logger.info(f"  Conta: {account_info.login} ({account_info.server})")
                self.logger.info(f"  Balance: {account_info.balance} {account_info.currency}")
            
            self.connected = True
            return True
            
        except Exception as e:
            self.logger.error(f"Erro na conexão MT5: {e}")
            return False
    
    def disconnect(self):
        """Desconecta do MT5."""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            self.logger.info("Desconectado do MT5")
    
    def get_available_symbols(self, pattern: str = None) -> List[str]:
        """
        Lista símbolos disponíveis no MT5.
        
        Args:
            pattern: Filtro opcional (ex: "*USD*")
            
        Returns:
            Lista de nomes de símbolos
        """
        if not self.connected:
            self.logger.error("Não conectado ao MT5")
            return []
        
        if pattern:
            symbols = mt5.symbols_get(pattern)
        else:
            symbols = mt5.symbols_get()
        
        return [s.name for s in symbols] if symbols else []
    
    def check_symbol_exists(self, symbol: str) -> Tuple[bool, str]:
        """
        Verifica se um símbolo existe e está disponível.
        
        Args:
            symbol: Nome do símbolo
            
        Returns:
            Tuple (existe, mensagem)
        """
        if not self.connected:
            return False, "Não conectado ao MT5"
        
        # Tentar selecionar o símbolo
        if not mt5.symbol_select(symbol, True):
            # Procurar símbolos similares
            similar = self.get_available_symbols(f"*{symbol}*")
            if similar:
                return False, f"Símbolo '{symbol}' não encontrado. Similares: {similar[:5]}"
            return False, f"Símbolo '{symbol}' não encontrado"
        
        info = mt5.symbol_info(symbol)
        if info:
            return True, f"Símbolo '{symbol}' disponível (spread: {info.spread})"
        
        return False, f"Símbolo '{symbol}' selecionado mas sem info"
    
    def download_h4_data(self, symbol: str, years: int = 5) -> Optional[pd.DataFrame]:
        """
        Baixa dados históricos H4 para um símbolo.
        
        Args:
            symbol: Símbolo a baixar (ex: EURUSD, BTCUSD)
            years: Número de anos de histórico
            
        Returns:
            DataFrame com dados OHLCV ou None
        """
        if not self.connected:
            self.logger.error("Não conectado ao MT5")
            return None
        
        # Verificar símbolo
        exists, msg = self.check_symbol_exists(symbol)
        if not exists:
            self.logger.error(msg)
            return None
        
        self.logger.info(f"Baixando {years} anos de dados H4 para {symbol}...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)
        
        try:
            # Download dos dados
            rates = mt5.copy_rates_range(
                symbol,
                mt5.TIMEFRAME_H4,
                start_date,
                end_date
            )
            
            if rates is None or len(rates) == 0:
                self.logger.error(f"Nenhum dado retornado para {symbol}")
                return None
            
            # Converter para DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Renomear colunas para padrão APEX-Lite
            df = df.rename(columns={
                'time': 'timestamp',
                'tick_volume': 'volume',
                'real_volume': 'volume_real',
                'spread': 'spread'
            })
            
            # Definir índice
            df = df.set_index('timestamp')
            
            # Selecionar colunas principais
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            optional_cols = ['spread', 'volume_real']
            
            cols_to_keep = required_cols + [c for c in optional_cols if c in df.columns]
            df = df[cols_to_keep]
            
            self.logger.info(f"✓ Baixados {len(df):,} candles H4 para {symbol}")
            self.logger.info(f"  Período: {df.index.min()} a {df.index.max()}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Erro ao baixar dados de {symbol}: {e}")
            return None
    
    def validate_data(self, df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
        """
        Valida qualidade dos dados baixados.
        
        Args:
            df: DataFrame com dados OHLCV
            symbol: Nome do símbolo (para logging)
            
        Returns:
            Dicionário com métricas de validação
        """
        if df is None or len(df) == 0:
            return {'valid': False, 'error': 'DataFrame vazio'}
        
        validation = {
            'valid': True,
            'symbol': symbol,
            'total_rows': len(df),
            'date_range': {
                'start': str(df.index.min()),
                'end': str(df.index.max()),
                'days': (df.index.max() - df.index.min()).days
            },
            'missing_values': df.isnull().sum().to_dict(),
            'price_stats': {
                'open': {'min': df['open'].min(), 'max': df['open'].max()},
                'close': {'min': df['close'].min(), 'max': df['close'].max()},
            },
            'volume_stats': {
                'total': int(df['volume'].sum()),
                'mean': float(df['volume'].mean()),
                'zeros': int((df['volume'] == 0).sum())
            }
        }
        
        # Verificar gaps significativos (> 24 horas para forex)
        time_diffs = df.index.to_series().diff()
        large_gaps = time_diffs[time_diffs > timedelta(hours=24)]
        validation['large_gaps'] = len(large_gaps)
        
        # Verificar consistência OHLC
        invalid_ohlc = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        ).sum()
        validation['invalid_ohlc'] = int(invalid_ohlc)
        
        if invalid_ohlc > 0:
            self.logger.warning(f"{symbol}: {invalid_ohlc} candles com OHLC inválido")
        
        return validation
    
    def save_to_parquet(self, df: pd.DataFrame, symbol: str) -> bool:
        """
        Salva DataFrame em formato Parquet.
        
        Args:
            df: DataFrame com dados
            symbol: Nome do símbolo
            
        Returns:
            True se salvou com sucesso
        """
        if df is None or len(df) == 0:
            self.logger.error(f"Nenhum dado para salvar ({symbol})")
            return False
        
        filepath = self.data_dir / f"{symbol}_H4.parquet"
        
        try:
            df.to_parquet(filepath, engine='pyarrow', compression='snappy')
            self.logger.info(f"✓ Salvo: {filepath} ({len(df):,} rows)")
            return True
        except Exception as e:
            self.logger.error(f"Erro ao salvar {filepath}: {e}")
            return False
    
    def download_all_symbols(self) -> Dict[str, Dict[str, Any]]:
        """
        Baixa dados para todos os símbolos configurados.
        
        Returns:
            Dicionário com resultados por símbolo
        """
        symbols = self.config.get('data', {}).get('symbols', [])
        years = self.config.get('data', {}).get('years_history', 5)
        
        if not symbols:
            self.logger.error("Nenhum símbolo configurado")
            return {}
        
        results = {}
        
        for symbol in symbols:
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Processando: {symbol}")
            self.logger.info(f"{'='*50}")
            
            # Download
            df = self.download_h4_data(symbol, years)
            
            if df is not None:
                # Validar
                validation = self.validate_data(df, symbol)
                
                # Salvar
                saved = self.save_to_parquet(df, symbol)
                
                results[symbol] = {
                    'success': True,
                    'rows': len(df),
                    'saved': saved,
                    'validation': validation
                }
            else:
                results[symbol] = {
                    'success': False,
                    'error': 'Download falhou'
                }
        
        return results


def main():
    """Função principal para teste."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    downloader = MT5H4Downloader()
    
    if downloader.connect():
        results = downloader.download_all_symbols()
        
        print("\n" + "="*60)
        print("RESUMO DO DOWNLOAD")
        print("="*60)
        
        for symbol, result in results.items():
            status = "✓" if result['success'] else "✗"
            if result['success']:
                print(f"{status} {symbol}: {result['rows']:,} candles")
            else:
                print(f"{status} {symbol}: {result.get('error', 'Erro desconhecido')}")
        
        downloader.disconnect()
    else:
        print("Falha na conexão com MT5")


if __name__ == "__main__":
    main()
