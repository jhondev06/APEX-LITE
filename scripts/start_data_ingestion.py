#!/usr/bin/env python3
"""
APEX-Lite Data Ingestion Script
Baixa dados históricos BTCUSDT e ETHUSDT do Binance Vision (1m, 3-5 anos)
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.utils.logger import setup_logger


def main():
    """Main data ingestion function"""
    logger = setup_logger(__name__)
    logger.info("Iniciando ingestão de dados APEX-Lite")
    
    # Load configuration
    try:
        config = load_config("config.yaml")
        logger.info("Configuração carregada")
    except Exception as e:
        logger.error(f"Erro ao carregar configuração: {e}")
        return False
    
    # Initialize downloader
    downloader = BinanceVisionDownloader(config)
    
    # Define symbols and date range (últimos 4 anos)
    symbols = ['BTCUSDT', 'ETHUSDT']
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=4*365)).strftime('%Y-%m-%d')  # 4 anos atrás
    
    logger.info(f"Símbolos: {symbols}")
    logger.info(f"Período: {start_date} até {end_date}")
    logger.info(f"Timeframe: 1m")
    
    # Check existing data
    for symbol in symbols:
        existing_range = downloader.get_available_data_range(symbol)
        if existing_range:
            logger.info(f"{symbol}: dados existentes de {existing_range[0]} até {existing_range[1]}")
        else:
            logger.info(f"{symbol}: nenhum dado existente")
    
    # Download data
    logger.info("Iniciando download...")
    
    success_count = 0
    for symbol in symbols:
        logger.info(f"\nBaixando dados para {symbol}...")
        
        try:
            # Download symbol data
            df = downloader.download_symbol_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval='1m'
            )
            
            if not df.empty:
                # Save processed data
                success = downloader.save_processed_data(symbol, df, validate=True)
                
                if success:
                    logger.info(f"{symbol}: {len(df)} registros salvos")
                    logger.info(f"{symbol}: período {df.index.min()} até {df.index.max()}")
                    success_count += 1
                else:
                    logger.error(f"{symbol}: falha ao salvar dados")
            else:
                logger.warning(f"{symbol}: nenhum dado baixado")
                
        except Exception as e:
            logger.error(f"{symbol}: erro durante download - {e}")
    
    # Summary
    logger.info(f"\nRESUMO:")
    logger.info(f"Símbolos processados com sucesso: {success_count}/{len(symbols)}")
    
    if success_count == len(symbols):
        logger.info("RESUMO:")
        logger.info("Ingestão de dados concluída com sucesso!")
        logger.info("Próximos passos:")
        logger.info("1. Executar feature engineering")
        logger.info("2. Gerar rótulos triple-barrier")
        logger.info("3. Treinar modelos Breakout e Trend")
        return True
    else:
        logger.warning("Ingestão parcialmente concluída")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)