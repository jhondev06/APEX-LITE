#!/usr/bin/env python3
"""
APEX-Lite Feature Engineering & Labeling Script - OPTIMIZED VERSION
Processa dados com chunking inteligente e paralelização para manter qualidade sem sacrificar performance
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
from typing import Tuple, List

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.utils.logger import setup_logger
from apex_lite.utils.math_utils import calculate_atr


def process_chunk_labels(chunk_data: pd.DataFrame, labeler: TripleBarrierLabeling,
                        chunk_idx: int, total_chunks: int) -> Tuple[pd.DataFrame, int]:
    """
    Processa labels para um chunk específico dos dados
    
    Args:
        chunk_data: Chunk dos dados OHLCV
        labeler: Instância do TripleBarrierLabeling
        chunk_idx: Índice do chunk atual
        total_chunks: Total de chunks
    
    Returns:
        Tuple com (labels_df, chunk_idx)
    """
    logger = setup_logger(f"chunk_{chunk_idx}")
    logger.info(f"Processando chunk {chunk_idx+1}/{total_chunks} ({len(chunk_data)} registros)")
    
    try:
        # Calcular ATR para volatilidade
        atr = calculate_atr(
            high=chunk_data['high'],
            low=chunk_data['low'],
            close=chunk_data['close'],
            window=14,
        )

        # Calcular barreiras e aplicar triple-barrier corretamente
        barriers = labeler.calculate_barriers(
            prices=chunk_data['close'], volatility=atr
        )
        labels = labeler.apply_triple_barrier(
            prices=chunk_data['close'], barriers=barriers
        )

        logger.info(
            f"Chunk {chunk_idx+1} concluído: {len(labels)} labels gerados"
        )
        return labels, chunk_idx
        
    except Exception as e:
        logger.error(f"Erro no chunk {chunk_idx+1}: {str(e)}")
        return pd.DataFrame(), chunk_idx


def process_symbol_features_labels_optimized(symbol: str, config, downloader, 
                                            tech_features, labeler) -> bool:
    """
    Processa features e labels para um símbolo com otimização de chunking
    
    Args:
        symbol: Símbolo de trading
        config: Objeto de configuração
        downloader: Instância do BinanceVisionDownloader
        tech_features: Instância do TechnicalFeatures
        labeler: Instância do TripleBarrierLabeling
    
    Returns:
        True se bem-sucedido
    """
    logger = setup_logger(__name__)
    logger.info(f"\n Processando {symbol} com OTIMIZAÇÃO AVANÇADA...")
    
    try:
        # Carregar dados OHLCV processados
        ohlcv_data = downloader.load_processed_data(symbol)
        
        if ohlcv_data.empty:
            logger.error(f" {symbol}: Nenhum dado encontrado")
            return False
        
        logger.info(f" {symbol}: {len(ohlcv_data):,} registros carregados")
        logger.info(f" {symbol}: {ohlcv_data.index.min()} até {ohlcv_data.index.max()}")
        
        # ========== GERAÇÃO DE FEATURES TÉCNICAS ==========
        logger.info(f" Gerando features técnicas para {symbol}...")
        
        # Features de preço
        price_features = tech_features.generate_price_features(ohlcv_data)
        logger.info(f" {len(price_features.columns)} features de preço geradas")
        
        # Indicadores técnicos
        technical_indicators = tech_features.generate_technical_indicators(ohlcv_data)
        logger.info(f" {len(technical_indicators.columns)} indicadores técnicos gerados")
        
        # Features de volume
        volume_features = tech_features.generate_volume_features(ohlcv_data)
        logger.info(f" {len(volume_features.columns)} features de volume geradas")
        
        # Features de regime
        regime_features = tech_features.generate_regime_features(ohlcv_data)
        logger.info(f" {len(regime_features.columns)} features de regime geradas")
        
        # Combinar todas as features
        all_features = pd.concat([
            price_features,
            technical_indicators,
            volume_features,
            regime_features
        ], axis=1)
        
        logger.info(f" Total de {len(all_features.columns)} features combinadas")
        
        # ========== GERAÇÃO OTIMIZADA DE LABELS ==========
        logger.info(f" Gerando labels com CHUNKING PARALELO para {symbol}...")
        
        # Configurar chunking inteligente
        chunk_size = 50000  # 50k registros por chunk (otimizado para memória)
        total_records = len(ohlcv_data)
        num_chunks = (total_records + chunk_size - 1) // chunk_size
        
        logger.info(f" Dividindo {total_records:,} registros em {num_chunks} chunks de ~{chunk_size:,}")
        
        # Processar chunks sequencialmente (estável; evita problemas de pickling)
        all_labels: List[pd.DataFrame] = []

        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, total_records)
            chunk_data = ohlcv_data.iloc[start_idx:end_idx].copy()
            labels_chunk, _ = process_chunk_labels(chunk_data, labeler, i, num_chunks)
            if not labels_chunk.empty:
                all_labels.append(labels_chunk)
            else:
                logger.warning(f"Chunk {i+1} retornou vazio")

        if not all_labels:
            logger.error(f" {symbol}: Nenhum label foi gerado")
            return False

        # Concatenar todos os labels
        combined_labels = pd.concat(all_labels, axis=0).sort_index()
        logger.info(f" {len(combined_labels)} labels totais gerados")
        
        # ========== ALINHAMENTO E LIMPEZA ==========
        logger.info(f" Alinhando features e labels...")
        
        # Alinhar features e labels pelos índices
        aligned_features, aligned_labels = all_features.align(combined_labels, join='inner')
        
        logger.info(f" Dados alinhados: {len(aligned_features)} registros")
        
        # Aplicar embargo usando o método do labeler
        logger.info(" Aplicando embargo...")
        embargoed_labels = labeler.apply_embargo(aligned_labels)
        aligned_features = aligned_features.loc[embargoed_labels.index]
        aligned_labels = embargoed_labels
        logger.info(f" Após embargo: {len(aligned_features)} registros")
        
        # ========== SALVAMENTO ==========
        logger.info(f" Salvando dados processados para {symbol}...")
        
        # Salvar features e labels
        features_path = Path(f"data/processed/{symbol}_features.parquet")
        labels_path = Path(f"data/processed/{symbol}_labels.parquet")
        
        aligned_features.to_parquet(features_path)
        aligned_labels.to_parquet(labels_path)
        
        # Salvar nomes das features
        feature_names_path = Path(f"data/processed/{symbol}_feature_names.txt")
        with open(feature_names_path, 'w') as f:
            for feature in aligned_features.columns:
                f.write(f"{feature}\n")
        
        # ========== RELATÓRIO FINAL ==========
        logger.info(f" Gerando relatório para {symbol}...")
        
        # Calcular estatísticas dos labels
        label_counts = aligned_labels['label'].value_counts().sort_index()
        label_distribution = (label_counts / len(aligned_labels) * 100).round(2)
        
        # Calcular período médio de retenção (minutos)
        avg_holding_period = aligned_labels['holding_period'].mean()

        # Calcular retorno médio (signed_return)
        avg_return = aligned_labels['signed_return'].mean()
        
        # Criar resumo
        summary = {
            'symbol': symbol,
            'total_features': len(aligned_features.columns),
            'total_samples': len(aligned_features),
            'date_range': {
                'start': str(aligned_features.index.min()),
                'end': str(aligned_features.index.max())
            },
            'label_distribution': {
                'sell': float(label_distribution.get(-1, 0)),
                'hold': float(label_distribution.get(0, 0)),
                'buy': float(label_distribution.get(1, 0))
            },
            'avg_holding_period_minutes': float(avg_holding_period),
            'avg_return_pct': float(avg_return * 100),
            'processing_method': 'optimized_chunking_parallel'
        }
        
        # Salvar resumo
        summary_path = Path(f"data/processed/{symbol}_summary.json")
        import json
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f" {symbol} processado com sucesso!")
        logger.info(f" Features: {summary['total_features']}")
        logger.info(f" Amostras: {summary['total_samples']:,}")
        logger.info(f" Distribuição: Buy {summary['label_distribution']['buy']:.1f}% | Hold {summary['label_distribution']['hold']:.1f}% | Sell {summary['label_distribution']['sell']:.1f}%")
        logger.info(f" Período médio: {summary['avg_holding_period_hours']:.1f}h")
        logger.info(f" Retorno médio: {summary['avg_return_pct']:.3f}%")
        
        # Limpeza de memória
        del ohlcv_data, all_features, combined_labels, aligned_features, aligned_labels
        gc.collect()
        
        return True
        
    except Exception as e:
        logger.error(f" Erro ao processar {symbol}: {str(e)}")
        return False


def main():
    """Função principal"""
    logger = setup_logger(__name__)
    logger.info(" Iniciando processamento OTIMIZADO de features e labels...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Inicializar componentes
        downloader = BinanceVisionDownloader(config)
        tech_features = TechnicalFeatures(config)
        labeler = TripleBarrierLabeling(config)
        
        # Processar cada símbolo
        symbols = config.data.symbols
        logger.info(f" Processando símbolos: {symbols}")
        
        success_count = 0
        for symbol in symbols:
            if process_symbol_features_labels_optimized(
                symbol, config, downloader, tech_features, labeler
            ):
                success_count += 1
            else:
                logger.error(f" Falha ao processar {symbol}")
        
        logger.info(f"\n Processamento concluído: {success_count}/{len(symbols)} símbolos")
        
        if success_count == len(symbols):
            logger.info(" Todos os símbolos processados com sucesso!")
            logger.info(" Pipeline de features e labels OTIMIZADO concluído!")
        else:
            logger.warning(f" {len(symbols) - success_count} símbolos falharam")
        
    except Exception as e:
        logger.error(f" Erro crítico: {str(e)}")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)