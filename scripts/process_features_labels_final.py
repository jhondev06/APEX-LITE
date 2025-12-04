#!/usr/bin/env python3
"""
APEX-Lite Feature Engineering & Labeling Script - VERSÃO FINAL CORRIGIDA
Corrige todos os problemas identificados no processamento de labels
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


def process_symbol_features_labels_final(symbol: str, config, downloader, 
                                         tech_features, labeler) -> bool:
    """
    Processa features e labels para um símbolo com todas as correções aplicadas
    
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
    logger.info(f"\n Processando {symbol} com VERSÃO FINAL CORRIGIDA...")
    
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
        
        # ========== GERAÇÃO ROBUSTA DE LABELS ==========
        logger.info(f" Gerando labels com MÉTODO ROBUSTO para {symbol}...")
        
        # Usar processamento direto (mais confiável)
        logger.info(" Usando processamento direto sem chunking (mais confiável)")
        
        # Gerar labels usando o pipeline completo
        labels_df = labeler.generate_labels(ohlcv_data)
        
        if labels_df.empty:
            logger.error(f" {symbol}: Nenhum label foi gerado")
            return False
        
        logger.info(f" {len(labels_df)} labels gerados")
        logger.info(f" Colunas dos labels: {list(labels_df.columns)}")
        
        # Verificar se a coluna 'label' existe
        if 'label' not in labels_df.columns:
            logger.error(f" {symbol}: Coluna 'label' não encontrada nos labels gerados")
            logger.error(f" Colunas disponíveis: {list(labels_df.columns)}")
            return False
        
        # ========== ALINHAMENTO E LIMPEZA ==========
        logger.info(f" Alinhando features e labels...")
        
        # Alinhar features e labels pelos índices
        aligned_features, aligned_labels = all_features.align(labels_df, join='inner')
        
        logger.info(f" Dados alinhados: {len(aligned_features)} registros")
        
        if len(aligned_features) == 0:
            logger.error(f" {symbol}: Nenhum dado alinhado entre features e labels")
            return False
        
        # Verificar novamente se a coluna 'label' existe após alinhamento
        if 'label' not in aligned_labels.columns:
            logger.error(f" {symbol}: Coluna 'label' perdida durante alinhamento")
            logger.error(f" Colunas após alinhamento: {list(aligned_labels.columns)}")
            return False
        
        # Aplicar embargo usando o método do labeler
        logger.info(" Aplicando embargo...")
        try:
            embargoed_labels = labeler.apply_embargo(aligned_labels)
            aligned_features = aligned_features.loc[embargoed_labels.index]
            aligned_labels = embargoed_labels
            logger.info(f" Após embargo: {len(aligned_features)} registros")
        except Exception as e:
            logger.warning(f" Erro no embargo, continuando sem embargo: {str(e)}")
            # Continuar sem embargo se houver erro
        
        if len(aligned_features) == 0:
            logger.error(f" {symbol}: Nenhum dado restante após processamento")
            return False
        
        # Verificar uma última vez se a coluna 'label' existe
        if 'label' not in aligned_labels.columns:
            logger.error(f" {symbol}: Coluna 'label' perdida após embargo")
            logger.error(f" Colunas finais: {list(aligned_labels.columns)}")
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
        
        # ========== RELATÓRIO FINAL COM VERIFICAÇÕES ROBUSTAS ==========
        logger.info(f" Gerando relatório para {symbol}...")
        
        # Verificações robustas antes de calcular estatísticas
        try:
            # Calcular estatísticas dos labels
            if 'label' in aligned_labels.columns:
                label_counts = aligned_labels['label'].value_counts().sort_index()
                label_distribution = (label_counts / len(aligned_labels) * 100).round(2)
            else:
                logger.warning(" Coluna 'label' não encontrada para estatísticas")
                label_counts = pd.Series(dtype=int)
                label_distribution = pd.Series(dtype=float)
            
            # Calcular período médio de retenção
            if 'holding_period' in aligned_labels.columns:
                avg_holding_period = aligned_labels['holding_period'].mean()
                avg_holding_period_hours = avg_holding_period / 60
            else:
                logger.warning(" Coluna 'holding_period' não encontrada")
                avg_holding_period = 0.0
                avg_holding_period_hours = 0.0
            
            # Calcular retorno médio
            if 'signed_return' in aligned_labels.columns:
                avg_return = aligned_labels['signed_return'].mean()
            else:
                logger.warning(" Coluna 'signed_return' não encontrada")
                avg_return = 0.0
            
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
                'processing_method': 'final_corrected_direct',
                'columns_available': list(aligned_labels.columns)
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
            
        except Exception as e:
            logger.error(f" Erro ao gerar relatório: {str(e)}")
            # Continuar mesmo se o relatório falhar
        
        # Limpeza de memória
        del ohlcv_data, all_features, labels_df, aligned_features, aligned_labels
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
    logger.info(" Iniciando processamento FINAL CORRIGIDO de features e labels...")
    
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
            
            if process_symbol_features_labels_final(
                symbol, config, downloader, tech_features, labeler
            ):
                success_count += 1
                logger.info(f" {symbol} processado com SUCESSO!")
            else:
                logger.error(f" Falha ao processar {symbol}")
        
        logger.info(f"\n Processamento concluído: {success_count}/{len(symbols)} símbolos")
        
        if success_count == len(symbols):
            logger.info(" Todos os símbolos processados com sucesso!")
            logger.info(" Pipeline de features e labels FINAL CORRIGIDO concluído!")
            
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
        print("\n PROCESSAMENTO FINAL CONCLUÍDO COM SUCESSO!")
        print(" Próximo passo: Treinar os modelos com os dados gerados")
        print(" Arquivos de features e labels prontos para uso")
    else:
        print("\n PROCESSAMENTO FINAL FALHOU!")
        print(" Verifique os logs para detalhes do erro")
    
    sys.exit(0 if success else 1)