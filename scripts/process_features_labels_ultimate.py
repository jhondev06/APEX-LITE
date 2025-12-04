#!/usr/bin/env python3
"""
APEX-Lite Feature Engineering & Labeling Script - ULTIMATE VERSION
Versão definitiva que resolve o problema de alinhamento preservando todas as colunas
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import gc
from typing import Tuple, List

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.utils.logger import setup_logger


def safe_align_dataframes(features_df: pd.DataFrame, labels_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Alinha DataFrames preservando todas as colunas usando intersection de índices
    
    Args:
        features_df: DataFrame com features
        labels_df: DataFrame com labels
    
    Returns:
        Tuple com (features_alinhadas, labels_alinhados)
    """
    logger = setup_logger(__name__)
    
    # Log estruturas antes do alinhamento
    logger.info(f"Features antes: {features_df.shape}, colunas: {len(features_df.columns)}")
    logger.info(f"Labels antes: {labels_df.shape}, colunas: {list(labels_df.columns)}")
    
    # Encontrar índices comuns
    common_indices = features_df.index.intersection(labels_df.index)
    logger.info(f"Índices comuns: {len(common_indices)}")
    
    if len(common_indices) == 0:
        logger.error("Nenhum índice comum encontrado!")
        return pd.DataFrame(), pd.DataFrame()
    
    # Alinhar usando índices comuns (preserva todas as colunas)
    aligned_features = features_df.loc[common_indices].copy()
    aligned_labels = labels_df.loc[common_indices].copy()
    
    # Verificar se preservou as colunas
    logger.info(f"Features depois: {aligned_features.shape}, colunas: {len(aligned_features.columns)}")
    logger.info(f"Labels depois: {aligned_labels.shape}, colunas: {list(aligned_labels.columns)}")
    
    # Verificação crítica da coluna 'label'
    if 'label' not in aligned_labels.columns:
        logger.error("CRÍTICO: Coluna 'label' não encontrada após alinhamento!")
        logger.error(f"Colunas disponíveis: {list(aligned_labels.columns)}")
        return pd.DataFrame(), pd.DataFrame()
    
    logger.info("Alinhamento bem-sucedido com preservação de colunas")
    return aligned_features, aligned_labels


def process_symbol_ultimate(symbol: str, config, downloader, tech_features, labeler) -> bool:
    """
    Processa features e labels para um símbolo com alinhamento seguro
    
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
    logger.info(f"Processando {symbol} com VERSÃO ULTIMATE...")
    
    try:
        # Carregar dados OHLCV processados
        ohlcv_data = downloader.load_processed_data(symbol)
        
        if ohlcv_data.empty:
            logger.error(f" {symbol}: Nenhum dado encontrado")
            return False
        
        logger.info(f" {symbol}: {len(ohlcv_data):,} registros carregados")
        logger.info(f" {symbol}: {ohlcv_data.index.min()} até {ohlcv_data.index.max()}")
        
        # ========== GERAÇÃO DE FEATURES TÉCNICAS ==========
        logger.info(f"Gerando features técnicas para {symbol}...")
        
        # Features de preço
        price_features = tech_features.generate_price_features(ohlcv_data)
        logger.info(f"{len(price_features.columns)} features de preço geradas")
        
        # Indicadores técnicos
        technical_indicators = tech_features.generate_technical_indicators(ohlcv_data)
        logger.info(f"{len(technical_indicators.columns)} indicadores técnicos gerados")
        
        # Features de volume
        volume_features = tech_features.generate_volume_features(ohlcv_data)
        logger.info(f"{len(volume_features.columns)} features de volume geradas")
        
        # Features de regime
        regime_features = tech_features.generate_regime_features(ohlcv_data)
        logger.info(f"{len(regime_features.columns)} features de regime geradas")
        
        # Combinar todas as features
        all_features = pd.concat([
            price_features,
            technical_indicators,
            volume_features,
            regime_features
        ], axis=1)
        
        logger.info(f"Total de {len(all_features.columns)} features combinadas")
        
        # ========== GERAÇÃO DE LABELS ==========
        logger.info(f"Gerando labels para {symbol}...")
        
        # Gerar labels usando o pipeline completo
        combined_labels = labeler.generate_labels(ohlcv_data)
        
        if combined_labels.empty:
            logger.error(f" {symbol}: Nenhum label foi gerado")
            return False
        
        logger.info(f" {len(combined_labels)} labels gerados")
        
        # Verificar estrutura dos labels
        logger.info(f" Colunas dos labels: {list(combined_labels.columns)}")
        
        if 'label' not in combined_labels.columns:
            logger.error(f" {symbol}: Coluna 'label' não encontrada nos labels gerados")
            logger.error(f" Colunas disponíveis: {list(combined_labels.columns)}")
            return False
        
        # ========== ALINHAMENTO SEGURO ==========
        logger.info(f"Alinhando features e labels com método seguro...")
        
        # Usar função de alinhamento seguro
        aligned_features, aligned_labels = safe_align_dataframes(all_features, combined_labels)
        
        if aligned_features.empty or aligned_labels.empty:
            logger.error(f" {symbol}: Falha no alinhamento")
            return False
        
        logger.info(f"Dados alinhados: {len(aligned_features)} registros")
        
        # Verificação final da coluna 'label'
        if 'label' not in aligned_labels.columns:
            logger.error(f" {symbol}: Coluna 'label' perdida durante alinhamento")
            logger.error(f" Colunas após alinhamento: {list(aligned_labels.columns)}")
            return False
        
        # ========== APLICAR EMBARGO (OPCIONAL) ==========
        logger.info("Aplicando embargo...")
        
        try:
            embargoed_labels = labeler.apply_embargo(aligned_labels)
            if not embargoed_labels.empty and 'label' in embargoed_labels.columns:
                aligned_features = aligned_features.loc[embargoed_labels.index]
                aligned_labels = embargoed_labels
                logger.info(f" Após embargo: {len(aligned_features)} registros")
            else:
                logger.warning("Problema no embargo, continuando sem embargo")
        except Exception as e:
            logger.warning(f"Erro no embargo, continuando sem embargo: {e}")
        
        # ========== SALVAMENTO ==========
        logger.info(f"Salvando dados processados para {symbol}...")
        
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
        logger.info(f"Gerando relatório para {symbol}...")
        
        # Verificar novamente se a coluna 'label' existe
        if 'label' in aligned_labels.columns:
            # Calcular estatísticas dos labels
            label_counts = aligned_labels['label'].value_counts().sort_index()
            label_distribution = (label_counts / len(aligned_labels) * 100).round(2)
            
            # Calcular período médio de retenção (se disponível)
            if 'holding_period' in aligned_labels.columns:
                avg_holding_period = aligned_labels['holding_period'].mean()
            else:
                avg_holding_period = 0
            
            # Calcular retorno médio (se disponível)
            if 'signed_return' in aligned_labels.columns:
                avg_return = aligned_labels['signed_return'].mean()
            else:
                avg_return = 0
        else:
            logger.error(f" {symbol}: Coluna 'label' não encontrada para relatório")
            label_distribution = {}
            avg_holding_period = 0
            avg_return = 0
        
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
            'processing_method': 'ultimate_safe_alignment'
        }
        
        # Salvar resumo
        summary_path = Path(f"data/processed/{symbol}_summary.json")
        import json
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f" {symbol} processado com sucesso!")
        logger.info(f"Features: {summary['total_features']}")
        logger.info(f"Amostras: {summary['total_samples']:,}")
        logger.info(f"Distribuição: Buy {summary['label_distribution']['buy']:.1f}% | Hold {summary['label_distribution']['hold']:.1f}% | Sell {summary['label_distribution']['sell']:.1f}%")
        logger.info(f"Período médio: {summary['avg_holding_period_minutes']:.1f}min")
        logger.info(f"Retorno médio: {summary['avg_return_pct']:.3f}%")
        
        # Limpeza de memória
        del ohlcv_data, all_features, combined_labels, aligned_features, aligned_labels
        gc.collect()
        
        return True
        
    except Exception as e:
        logger.error(f" Erro ao processar {symbol}: {str(e)}")
        import traceback
        logger.error(f" Traceback: {traceback.format_exc()}")
        return False


def main():
    """Função principal"""
    logger = setup_logger(__name__)
    logger.info("Iniciando processamento ULTIMATE de features e labels...")
    
    try:
        # Carregar configuração
        config = load_config()
        
        # Inicializar componentes
        downloader = BinanceVisionDownloader(config)
        tech_features = TechnicalFeatures(config)
        labeler = TripleBarrierLabeling(config)
        
        # Processar cada símbolo
        symbols = config.data.symbols
        logger.info(f"Processando símbolos: {symbols}")
        
        success_count = 0
        for symbol in symbols:
            if process_symbol_ultimate(
                symbol, config, downloader, tech_features, labeler
            ):
                success_count += 1
            else:
                logger.error(f" Falha ao processar {symbol}")
        
        logger.info(f"\nProcessamento concluído: {success_count}/{len(symbols)} símbolos")
        
        if success_count == len(symbols):
            logger.info(" Todos os símbolos processados com sucesso!")
            logger.info("Pipeline de features e labels ULTIMATE concluído!")
        else:
            logger.warning(f" {len(symbols) - success_count} símbolos falharam")
        
    except Exception as e:
        logger.error(f" Erro crítico: {str(e)}")
        import traceback
        logger.error(f" Traceback: {traceback.format_exc()}")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)