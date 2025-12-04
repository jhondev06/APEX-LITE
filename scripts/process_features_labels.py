#!/usr/bin/env python3
"""
APEX-Lite Feature Engineering & Labeling Script
Processa dados baixados para gerar features técnicas e rótulos triple-barrier
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.utils.logger import setup_logger
from apex_lite.utils.math_utils import calculate_atr


def process_symbol_features_labels(symbol: str, config, downloader, 
                                  tech_features, labeler) -> bool:
    """Process features and labels for a single symbol
    
    Args:
        symbol: Trading symbol
        config: Configuration object
        downloader: BinanceVisionDownloader instance
        tech_features: TechnicalFeatures instance
        labeler: TripleBarrierLabeling instance
    
    Returns:
        True if successful
    """
    logger = setup_logger(__name__)
    logger.info(f"\nProcessando {symbol}...")
    
    try:
        # Load processed OHLCV data
        ohlcv_data = downloader.load_processed_data(symbol)
        
        if ohlcv_data.empty:
            logger.error(f" {symbol}: Nenhum dado encontrado")
            return False
        
        logger.info(f" {symbol}: {len(ohlcv_data)} registros carregados")
        logger.info(f" {symbol}: {ohlcv_data.index.min()} até {ohlcv_data.index.max()}")
        
        # Generate technical features
        logger.info(f" {symbol}: Gerando features técnicas...")
        
        # Price features
        price_features = tech_features.generate_price_features(ohlcv_data)
        logger.info(f" {symbol}: {len(price_features.columns)} price features")
        
        # Technical indicators
        tech_indicators = tech_features.generate_technical_indicators(ohlcv_data)
        logger.info(f" {symbol}: {len(tech_indicators.columns)} technical indicators")
        
        # Volume features
        volume_features = tech_features.generate_volume_features(ohlcv_data)
        logger.info(f" {symbol}: {len(volume_features.columns)} volume features")
        
        # Regime features
        regime_features = tech_features.generate_regime_features(ohlcv_data)
        logger.info(f" {symbol}: {len(regime_features.columns)} regime features")
        
        # Microstructure features
        micro_features = tech_features.generate_microstructure_features(ohlcv_data)
        logger.info(f" {symbol}: {len(micro_features.columns)} microstructure features")
        
        # Combine all features
        all_features = pd.concat([
            price_features,
            tech_indicators, 
            volume_features,
            regime_features,
            micro_features
        ], axis=1)
        
        # Remove duplicated columns
        all_features = all_features.loc[:, ~all_features.columns.duplicated()]
        
        logger.info(f" {symbol}: {len(all_features.columns)} features totais")
        
        # Generate triple-barrier labels
        logger.info(f" {symbol}: Gerando rótulos triple-barrier...")
        
        # Calculate ATR for volatility measure
        atr = calculate_atr(
            ohlcv_data['high'], 
            ohlcv_data['low'], 
            ohlcv_data['close'], 
            window=14
        )
        
        # Calculate barriers
        barriers = labeler.calculate_barriers(
            prices=ohlcv_data['close'],
            volatility=atr
        )
        
        # Apply triple barrier method
        labels_data = labeler.apply_triple_barrier(
            prices=ohlcv_data['close'],
            barriers=barriers
        )
        
        if labels_data.empty:
            logger.error(f" {symbol}: Falha ao gerar rótulos")
            return False
        
        logger.info(f" {symbol}: {len(labels_data)} rótulos gerados")
        
        # Label distribution
        label_counts = labels_data['label'].value_counts().sort_index()
        logger.info(f" {symbol}: Distribuição de rótulos: {dict(label_counts)}")
        
        # Align features and labels
        logger.info(f" {symbol}: Alinhando features e rótulos...")
        
        # labels_data já vem indexado por timestamp
        labels_df = labels_data
        
        # Align indices
        common_index = all_features.index.intersection(labels_df.index)
        
        if len(common_index) == 0:
            logger.error(f" {symbol}: Nenhum índice comum entre features e rótulos")
            return False
        
        aligned_features = all_features.loc[common_index]
        aligned_labels = labels_df.loc[common_index]
        
        logger.info(f" {symbol}: {len(common_index)} amostras alinhadas")
        
        # Apply embargo (remove overlapping samples)
        logger.info(f" {symbol}: Aplicando embargo...")
        
        embargoed_labels = labeler.apply_embargo(
            labels_df=aligned_labels
        )
        
        final_features = aligned_features.loc[embargoed_labels.index]
        final_labels = embargoed_labels
        
        logger.info(f" {symbol}: {len(final_features)} amostras após embargo")
        
        # Save processed data
        logger.info(f" {symbol}: Salvando dados processados...")
        
        # Create output directory
        output_dir = Path(config.data.data_path) / "processed" / "features_labels"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save features
        features_path = output_dir / f"{symbol}_features.parquet"
        final_features.to_parquet(features_path, compression='snappy')
        logger.info(f" {symbol}: Features salvas em {features_path}")
        
        # Save labels
        labels_path = output_dir / f"{symbol}_labels.parquet"
        final_labels.to_parquet(labels_path, compression='snappy')
        logger.info(f" {symbol}: Rótulos salvos em {labels_path}")
        
        # Save feature names for later use
        feature_names_path = output_dir / f"{symbol}_feature_names.txt"
        with open(feature_names_path, 'w') as f:
            for col in final_features.columns:
                f.write(f"{col}\n")
        
        # Generate summary report
        summary = {
            'symbol': symbol,
            'total_samples': len(final_features),
            'num_features': len(final_features.columns),
            'date_range': f"{final_features.index.min()} to {final_features.index.max()}",
            'label_distribution': dict(final_labels['label'].value_counts()),
            'avg_holding_period_minutes': final_labels['holding_period'].mean(),
            'avg_return': final_labels['signed_return'].mean(),
            'return_std': final_labels['signed_return'].std(),
            'processed_at': datetime.now().isoformat()
        }
        
        summary_path = output_dir / f"{symbol}_summary.json"
        import json
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f" {symbol}: Resumo salvo em {summary_path}")
        logger.info(f" {symbol}: Processamento concluído com sucesso!")
        
        return True
        
    except Exception as e:
        logger.error(f" {symbol}: Erro durante processamento - {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main feature processing function"""
    logger = setup_logger(__name__)
    logger.info(" Iniciando processamento de features e rótulos APEX-Lite")
    
    # Load configuration
    try:
        config = load_config("config.yaml")
        logger.info(" Configuração carregada")
    except Exception as e:
        logger.error(f" Erro ao carregar configuração: {e}")
        return False
    
    # Initialize components
    downloader = BinanceVisionDownloader(config)
    tech_features = TechnicalFeatures(config)
    labeler = TripleBarrierLabeling(config)
    
    # Process symbols
    symbols = ['BTCUSDT', 'ETHUSDT']
    logger.info(f" Processando símbolos: {symbols}")
    
    success_count = 0
    for symbol in symbols:
        success = process_symbol_features_labels(
            symbol, config, downloader, tech_features, labeler
        )
        if success:
            success_count += 1
    
    # Summary
    logger.info(f"\n RESUMO FINAL:")
    logger.info(f" Símbolos processados com sucesso: {success_count}/{len(symbols)}")
    
    if success_count == len(symbols):
        logger.info(" Processamento de features e rótulos concluído!")
        logger.info("\n Próximos passos:")
        logger.info("1. Treinar modelos Breakout e Trend")
        logger.info("2. Implementar sistema de gating")
        logger.info("3. Executar backtest")
        return True
    else:
        logger.warning(" Processamento parcialmente concluído")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)