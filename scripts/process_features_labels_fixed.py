#!/usr/bin/env python3
"""
APEX-Lite Feature Engineering & Labeling Script - FIXED VERSION
Corrige o problema de chunking identificado no diagnóstico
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


def process_symbol_features_labels_fixed(symbol: str, config, downloader, 
                                         tech_features, labeler) -> bool:
    """
    Processa features e labels para um símbolo com lógica de chunking CORRIGIDA
    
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
    logger.info(f"\n Processando {symbol} com LÓGICA CORRIGIDA...")
    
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
        
        # ========== GERAÇÃO CORRIGIDA DE LABELS ==========
        logger.info(f" Gerando labels com LÓGICA CORRIGIDA para {symbol}...")
        
        # OPÇÃO 1: Processamento direto sem chunking (mais seguro)
        if len(ohlcv_data) <= 100000:  # Para datasets menores que 100k registros
            logger.info(" Usando processamento direto (sem chunking)")
            labels_df = labeler.generate_labels(ohlcv_data)
            
            if labels_df.empty:
                logger.error(f" {symbol}: Nenhum label foi gerado")
                return False
            
            logger.info(f" {len(labels_df)} labels gerados diretamente")
            combined_labels = labels_df
        
        else:
            # OPÇÃO 2: Chunking com overlap adequado
            logger.info(" Usando chunking com overlap adequado")
            
            # Configurar chunking com overlap
            chunk_size = 20000  # Chunks menores para maior estabilidade
            horizon_minutes = config.labeling.horizon
            overlap_size = horizon_minutes + 20  # Overlap de 80 minutos (segurança extra)
            
            total_records = len(ohlcv_data)
            
            # Calcular chunks com overlap
            chunks_info = []
            start_idx = 0
            chunk_idx = 0
            
            while start_idx < total_records:
                end_idx = min(start_idx + chunk_size, total_records)
                
                # Para chunks que não são o primeiro, incluir overlap
                if chunk_idx > 0:
                    actual_start = max(0, start_idx - overlap_size)
                else:
                    actual_start = start_idx
                
                chunks_info.append({
                    'chunk_idx': chunk_idx,
                    'actual_start': actual_start,
                    'end_idx': end_idx,
                    'label_start': start_idx,  # Onde começar a extrair labels válidos
                    'label_end': end_idx
                })
                
                start_idx = end_idx
                chunk_idx += 1
            
            logger.info(f" Dividindo {total_records:,} registros em {len(chunks_info)} chunks com overlap de {overlap_size} minutos")
            
            # Processar chunks com overlap
            all_labels: List[pd.DataFrame] = []
            
            for chunk_info in chunks_info:
                chunk_idx = chunk_info['chunk_idx']
                actual_start = chunk_info['actual_start']
                end_idx = chunk_info['end_idx']
                label_start = chunk_info['label_start']
                label_end = chunk_info['label_end']
                
                logger.info(f" Processando chunk {chunk_idx+1}/{len(chunks_info)} (dados: {actual_start}-{end_idx}, labels: {label_start}-{label_end})")
                
                try:
                    # Extrair dados do chunk com overlap
                    chunk_data = ohlcv_data.iloc[actual_start:end_idx].copy()
                    
                    if len(chunk_data) < horizon_minutes:
                        logger.warning(f" Chunk {chunk_idx+1} muito pequeno ({len(chunk_data)} < {horizon_minutes}), pulando")
                        continue
                    
                    # Gerar labels para o chunk
                    chunk_labels = labeler.generate_labels(chunk_data)
                    
                    if chunk_labels.empty:
                        logger.warning(f" Chunk {chunk_idx+1} não gerou labels")
                        continue
                    
                    # Extrair apenas os labels da região válida (sem overlap)
                    chunk_start_time = ohlcv_data.index[label_start]
                    chunk_end_time = ohlcv_data.index[label_end-1] if label_end < len(ohlcv_data) else ohlcv_data.index[-1]
                    
                    valid_labels = chunk_labels[
                        (chunk_labels.index >= chunk_start_time) & 
                        (chunk_labels.index <= chunk_end_time)
                    ].copy()
                    
                    if not valid_labels.empty:
                        all_labels.append(valid_labels)
                        logger.info(f" Chunk {chunk_idx+1}: {len(valid_labels)} labels válidos extraídos")
                    else:
                        logger.warning(f" Chunk {chunk_idx+1}: nenhum label válido na região")
                
                except Exception as e:
                    logger.error(f" Erro no chunk {chunk_idx+1}: {str(e)}")
                    continue
            
            if not all_labels:
                logger.error(f" {symbol}: Nenhum label foi gerado em nenhum chunk")
                return False
            
            # Concatenar todos os labels
            combined_labels = pd.concat(all_labels, axis=0).sort_index()
            
            # Remover duplicatas que podem ter surgido do overlap
            combined_labels = combined_labels[~combined_labels.index.duplicated(keep='first')]
            
            logger.info(f" {len(combined_labels)} labels totais gerados (após remoção de duplicatas)")
        
        # ========== ALINHAMENTO E LIMPEZA ==========
        logger.info(f" Alinhando features e labels...")
        
        # Alinhar features e labels pelos índices
        aligned_features, aligned_labels = all_features.align(combined_labels, join='inner')
        
        logger.info(f" Dados alinhados: {len(aligned_features)} registros")
        
        if len(aligned_features) == 0:
            logger.error(f" {symbol}: Nenhum dado alinhado entre features e labels")
            return False
        
        # Aplicar embargo usando o método do labeler
        logger.info(" Aplicando embargo...")
        embargoed_labels = labeler.apply_embargo(aligned_labels)
        aligned_features = aligned_features.loc[embargoed_labels.index]
        aligned_labels = embargoed_labels
        logger.info(f" Após embargo: {len(aligned_features)} registros")
        
        if len(aligned_features) == 0:
            logger.error(f" {symbol}: Nenhum dado restante após embargo")
            return False
        
        # ========== SALVAMENTO ==========
        logger.info(f" Salvando dados processados para {symbol}...")
        
        # Criar diretório se não existir
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Salvar features e labels
        features_path = output_dir / f"{symbol}_features.parquet"
        labels_path = output_dir / f"{symbol}_labels.parquet"
        
        aligned_features.to_parquet(features_path)
        aligned_labels.to_parquet(labels_path)
        
        # Salvar nomes das features
        feature_names_path = output_dir / f"{symbol}_feature_names.txt"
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
        avg_holding_period_hours = avg_holding_period / 60
        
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
            'avg_holding_period_hours': float(avg_holding_period_hours),
            'avg_return_pct': float(avg_return * 100),
            'processing_method': 'fixed_chunking_with_overlap'
        }
        
        # Salvar resumo
        summary_path = output_dir / f"{symbol}_summary.json"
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
        import traceback
        logger.error(traceback.format_exc())
        return False


def main():
    """Função principal"""
    logger = setup_logger(__name__)
    logger.info(" Iniciando processamento CORRIGIDO de features e labels...")
    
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
            logger.info(f"\n{'='*60}")
            logger.info(f" Iniciando processamento de {symbol}")
            logger.info(f"{'='*60}")
            
            if process_symbol_features_labels_fixed(
                symbol, config, downloader, tech_features, labeler
            ):
                success_count += 1
                logger.info(f" {symbol} processado com SUCESSO!")
            else:
                logger.error(f" Falha ao processar {symbol}")
        
        logger.info(f"\n Processamento concluído: {success_count}/{len(symbols)} símbolos")
        
        if success_count == len(symbols):
            logger.info(" Todos os símbolos processados com sucesso!")
            logger.info(" Pipeline de features e labels CORRIGIDO concluído!")
            
            # Listar arquivos gerados
            logger.info("\n Arquivos gerados:")
            output_dir = Path("data/processed")
            for symbol in symbols:
                features_file = output_dir / f"{symbol}_features.parquet"
                labels_file = output_dir / f"{symbol}_labels.parquet"
                summary_file = output_dir / f"{symbol}_summary.json"
                
                if features_file.exists():
                    logger.info(f" {features_file}")
                if labels_file.exists():
                    logger.info(f" {labels_file}")
                if summary_file.exists():
                    logger.info(f" {summary_file}")
        else:
            logger.warning(f" {len(symbols) - success_count} símbolos falharam")
        
        return success_count == len(symbols)
        
    except Exception as e:
        logger.error(f" Erro crítico: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
        print(" Próximo passo: Treinar os modelos com os dados gerados")
    else:
        print("\n PROCESSAMENTO FALHOU!")
        print(" Verifique os logs para detalhes do erro")
    
    sys.exit(0 if success else 1)