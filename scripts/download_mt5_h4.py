#!/usr/bin/env python3
"""
APEX-Lite MT5 H4 Data Download Script

Script para baixar 5 anos de dados históricos H4 do MetaTrader 5.
Símbolos configurados: EURUSD, BTCUSD

Uso:
    python scripts/download_mt5_h4.py

Requisitos:
    - MetaTrader 5 instalado e aberto no Windows
    - Credenciais configuradas em config.yaml

Autor: APEX-Lite Team
Data: 2025-12-24
"""

import sys
import os
from pathlib import Path
import logging
from datetime import datetime

# Adicionar diretório raiz ao path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from apex_lite.ingest.mt5_h4_downloader import MT5H4Downloader


def setup_logging():
    """Configura logging para o script."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"mt5_download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("MT5Download")


def print_banner():
    """Exibe banner do script."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                    APEX-Lite MT5 Downloader                  ║
║                  Download de Dados Históricos H4             ║
╚══════════════════════════════════════════════════════════════╝
    """)


def print_summary(results: dict):
    """
    Exibe resumo formatado dos resultados.
    
    Args:
        results: Dicionário com resultados por símbolo
    """
    print("\n" + "="*60)
    print("📊 RESUMO DO DOWNLOAD")
    print("="*60)
    
    total_rows = 0
    success_count = 0
    
    for symbol, result in results.items():
        if result['success']:
            success_count += 1
            rows = result['rows']
            total_rows += rows
            
            validation = result.get('validation', {})
            date_range = validation.get('date_range', {})
            
            print(f"\n✓ {symbol}")
            print(f"  • Candles: {rows:,}")
            print(f"  • Período: {date_range.get('start', 'N/A')[:10]} a {date_range.get('end', 'N/A')[:10]}")
            print(f"  • Dias: {date_range.get('days', 'N/A')}")
            
            if validation.get('invalid_ohlc', 0) > 0:
                print(f"  ⚠ OHLC inválidos: {validation['invalid_ohlc']}")
            if validation.get('large_gaps', 0) > 0:
                print(f"  ⚠ Gaps > 24h: {validation['large_gaps']}")
        else:
            print(f"\n✗ {symbol}")
            print(f"  • Erro: {result.get('error', 'Erro desconhecido')}")
    
    print("\n" + "-"*60)
    print(f"Total: {success_count}/{len(results)} símbolos | {total_rows:,} candles")
    print("="*60)


def check_mt5_prerequisites(logger):
    """Verifica pré-requisitos do MT5."""
    try:
        import MetaTrader5 as mt5
        logger.info("✓ Biblioteca MetaTrader5 disponível")
        return True
    except ImportError:
        logger.error("✗ Biblioteca MetaTrader5 não instalada")
        logger.error("  Execute: pip install MetaTrader5")
        return False


def main():
    """Função principal do script."""
    print_banner()
    
    logger = setup_logging()
    logger.info("Iniciando download de dados MT5 H4...")
    
    # Verificar pré-requisitos
    if not check_mt5_prerequisites(logger):
        sys.exit(1)
    
    # Criar downloader
    config_path = Path(project_root) / "config.yaml"
    if not config_path.exists():
        logger.error(f"Arquivo de configuração não encontrado: {config_path}")
        sys.exit(1)
    
    downloader = MT5H4Downloader(str(config_path))
    
    # Conectar ao MT5
    print("\n📡 Conectando ao MetaTrader 5...")
    if not downloader.connect():
        logger.error("Falha na conexão com MT5")
        logger.error("Verifique se:")
        logger.error("  1. MetaTrader 5 está instalado")
        logger.error("  2. Terminal MT5 está aberto")
        logger.error("  3. Credenciais em config.yaml estão corretas")
        sys.exit(1)
    
    try:
        # Listar símbolos disponíveis para debug
        print("\n🔍 Verificando símbolos...")
        symbols_config = downloader.config.get('data', {}).get('symbols', [])
        
        for symbol in symbols_config:
            exists, msg = downloader.check_symbol_exists(symbol)
            if exists:
                logger.info(f"✓ {msg}")
            else:
                logger.warning(f"⚠ {msg}")
        
        # Iniciar download
        print("\n📥 Iniciando download de dados H4...")
        print("   Isso pode levar alguns minutos...\n")
        
        start_time = datetime.now()
        results = downloader.download_all_symbols()
        elapsed = datetime.now() - start_time
        
        # Exibir resumo
        print_summary(results)
        
        logger.info(f"Download concluído em {elapsed.total_seconds():.1f} segundos")
        
        # Informações sobre arquivos salvos
        data_dir = downloader.data_dir
        print(f"\n📁 Arquivos salvos em: {data_dir.absolute()}")
        
        for f in data_dir.glob("*.parquet"):
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"   • {f.name} ({size_mb:.2f} MB)")
        
    except KeyboardInterrupt:
        logger.warning("Download interrompido pelo usuário")
    except Exception as e:
        logger.error(f"Erro durante download: {e}")
        raise
    finally:
        # Sempre desconectar
        downloader.disconnect()
    
    print("\n✅ Script finalizado!\n")


if __name__ == "__main__":
    main()
