#!/usr/bin/env python3
"""
Script de diagnóstico para investigar a estrutura dos labels
Identificar por que a coluna 'label' não está sendo criada
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.utils.logger import setup_logger
from apex_lite.utils.math_utils import calculate_atr

def debug_labels_structure():
    """Diagnosticar a estrutura dos labels gerados"""
    logger = setup_logger(__name__)
    logger.info(" Iniciando diagnóstico da estrutura de labels...")
    
    try:
        # Carregar configuração
        config = load_config()
        logger.info(" Configuração carregada")
        
        # Inicializar componentes
        downloader = BinanceVisionDownloader(config)
        labeler = TripleBarrierLabeling(config)
        logger.info(" Componentes inicializados")
        
        # Carregar uma pequena amostra de dados
        symbol = "BTCUSDT"
        ohlcv_data = downloader.load_processed_data(symbol)
        
        if ohlcv_data.empty:
            logger.error(f" Nenhum dado encontrado para {symbol}")
            return False
        
        # Usar apenas 1000 registros para teste rápido
        test_data = ohlcv_data.head(1000).copy()
        logger.info(f" Testando com {len(test_data)} registros")
        logger.info(f" Período: {test_data.index.min()} até {test_data.index.max()}")
        
        # Testar geração de labels passo a passo
        logger.info("\n PASSO 1: Testando cálculo de ATR...")
        atr = calculate_atr(
            high=test_data['high'],
            low=test_data['low'],
            close=test_data['close'],
            window=14
        )
        logger.info(f" ATR calculado: {len(atr)} valores, média: {atr.mean():.4f}")
        
        logger.info("\n PASSO 2: Testando cálculo de barriers...")
        barriers = labeler.calculate_barriers(
            prices=test_data['close'],
            volatility=atr
        )
        logger.info(f" Barriers calculados: {barriers.shape}")
        logger.info(f" Colunas dos barriers: {list(barriers.columns)}")
        logger.info(f" Primeiras 3 linhas dos barriers:")
        print(barriers.head(3))
        
        logger.info("\n PASSO 3: Testando aplicação do triple-barrier...")
        labels_raw = labeler.apply_triple_barrier(
            prices=test_data['close'],
            barriers=barriers
        )
        
        logger.info(f" Labels brutos gerados: {labels_raw.shape}")
        logger.info(f" Colunas dos labels brutos: {list(labels_raw.columns)}")
        
        if labels_raw.empty:
            logger.error(" Nenhum label foi gerado pela função apply_triple_barrier")
            return False
        
        # Mostrar estrutura detalhada
        logger.info(f"\n ESTRUTURA DETALHADA DOS LABELS:")
        logger.info(f"Shape: {labels_raw.shape}")
        logger.info(f"Colunas: {list(labels_raw.columns)}")
        logger.info(f"Tipos de dados:")
        print(labels_raw.dtypes)
        
        logger.info(f"\n PRIMEIRAS 5 LINHAS DOS LABELS:")
        print(labels_raw.head())
        
        logger.info(f"\n ÚLTIMAS 5 LINHAS DOS LABELS:")
        print(labels_raw.tail())
        
        # Verificar se existe coluna 'label'
        if 'label' in labels_raw.columns:
            logger.info(" Coluna 'label' encontrada!")
            label_counts = labels_raw['label'].value_counts().sort_index()
            logger.info(f" Distribuição de labels: {dict(label_counts)}")
        else:
            logger.error(" Coluna 'label' NÃO encontrada!")
            logger.info(" Investigando colunas disponíveis...")
            
            # Procurar colunas similares
            similar_cols = [col for col in labels_raw.columns if 'label' in col.lower()]
            if similar_cols:
                logger.info(f" Colunas similares encontradas: {similar_cols}")
            
            # Mostrar valores únicos de cada coluna
            for col in labels_raw.columns:
                if labels_raw[col].dtype in ['int64', 'float64', 'object']:
                    unique_vals = labels_raw[col].unique()
                    if len(unique_vals) <= 10:
                        logger.info(f" Coluna '{col}' - valores únicos: {unique_vals}")
                    else:
                        logger.info(f" Coluna '{col}' - {len(unique_vals)} valores únicos")
        
        logger.info("\n PASSO 4: Testando pipeline completo...")
        labels_complete = labeler.generate_labels(test_data)
        
        logger.info(f" Pipeline completo executado: {labels_complete.shape}")
        logger.info(f" Colunas do pipeline completo: {list(labels_complete.columns)}")
        
        if 'label' in labels_complete.columns:
            logger.info(" Coluna 'label' encontrada no pipeline completo!")
            label_counts = labels_complete['label'].value_counts().sort_index()
            logger.info(f" Distribuição final de labels: {dict(label_counts)}")
        else:
            logger.error(" Coluna 'label' ainda NÃO encontrada no pipeline completo!")
        
        logger.info("\n DIAGNÓSTICO CONCLUÍDO!")
        return True
        
    except Exception as e:
        logger.error(f" Erro durante diagnóstico: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    success = debug_labels_structure()
    if success:
        print("\n Diagnóstico concluído com sucesso!")
    else:
        print("\n Diagnóstico falhou!")
    
    sys.exit(0 if success else 1)