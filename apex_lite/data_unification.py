#!/usr/bin/env python3
"""
APEX-Lite Data Unification Module

Este módulo implementa a unificação do dataset para treinamento:
- Combina dados de BTCUSDT e ETHUSDT
- Filtra labels Hold (mantém apenas Buy/Sell)
- Cria target binário: Buy=1, Sell=0
- Prepara dados para treinamento de especialistas

Autor: APEX-Lite Team
Data: 2025-01-15
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Dict, List, Optional
import yaml
from sklearn.model_selection import train_test_split

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataUnifier:
    """
    Classe para unificar datasets de múltiplos símbolos para treinamento.
    
    Funcionalidades:
    - Carrega dados processados de múltiplos símbolos
    - Filtra labels Hold
    - Cria target binário
    - Balanceia classes se necessário
    - Divide em train/validation/test
    """
    
    def __init__(self, config_path: str = "configs/system.yaml"):
        """
        Inicializa o unificador de dados.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.config = self._load_config(config_path)
        self.data_dir = Path(self.config['data']['processed_data_dir'])
        self.symbols = self.config['data']['symbols']
        
        # Estatísticas
        self.stats = {
            'original_samples': 0,
            'filtered_samples': 0,
            'final_samples': 0,
            'class_distribution': {},
            'symbols_distribution': {}
        }
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configuração do sistema."""
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_symbol_data(self, symbol: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Carrega dados de features e labels para um símbolo.
        
        Args:
            symbol: Símbolo a carregar (ex: 'BTCUSDT')
            
        Returns:
            Tuple com (features, labels)
        """
        logger.info(f"Carregando dados para {symbol}...")
        
        # Carregar features
        features_path = self.data_dir / f"{symbol}_features.parquet"
        if not features_path.exists():
            raise FileNotFoundError(f"Arquivo de features não encontrado: {features_path}")
        
        features = pd.read_parquet(features_path)
        logger.info(f"Features carregadas: {features.shape}")
        
        # Carregar labels
        labels_path = self.data_dir / f"{symbol}_labels.parquet"
        if not labels_path.exists():
            raise FileNotFoundError(f"Arquivo de labels não encontrado: {labels_path}")
        
        labels = pd.read_parquet(labels_path)
        logger.info(f"Labels carregadas: {labels.shape}")
        
        # Adicionar coluna de símbolo
        features['symbol'] = symbol
        labels['symbol'] = symbol
        
        return features, labels
    
    def filter_hold_labels(self, labels: pd.DataFrame) -> pd.DataFrame:
        """
        Filtra labels Hold, mantendo apenas Buy e Sell.

        Args:
            labels: DataFrame com labels originais
            
        Returns:
            DataFrame filtrado sem Hold
        """
        original_count = len(labels)
        
        # Verificar tipo dos labels
        unique_labels = labels['label'].unique()
        logger.info(f"Labels únicos encontrados: {unique_labels}")
        
        # Filtrar Hold (pode ser string 'hold' ou numérico 1)
        if labels['label'].dtype == 'object':  # String labels
            filtered_labels = labels[labels['label'] != 'hold'].copy()
        else:  # Numeric labels
            filtered_labels = labels[labels['label'] != 1].copy()
        
        filtered_count = len(filtered_labels)
        logger.info(f"Filtrados {original_count - filtered_count} labels Hold")
        logger.info(f"Restaram {filtered_count} labels (Buy/Sell)")
        
        return filtered_labels
    
    def create_binary_target(self, labels: pd.DataFrame) -> pd.DataFrame:
        """
        Cria target binário: Buy=1, Sell=0.

        Args:
            labels: DataFrame com labels filtrados
            
        Returns:
            DataFrame com target binário
        """
        labels_binary = labels.copy()
        
        # Mapear labels para binário baseado no tipo
        if labels_binary['label'].dtype == 'object':  # String labels
            label_mapping = {
                'buy': 1,   # Buy -> 1
                'sell': 0   # Sell -> 0
            }
        else:  # Numeric labels (baseado no diagnóstico: 1=Hold, -1=Sell, 0=Buy)
            label_mapping = {
                0: 1,   # Buy (0) -> 1
                -1: 0   # Sell (-1) -> 0
                # Hold (1) já foi filtrado
            }
        
        labels_binary['target'] = labels_binary['label'].map(label_mapping)
        
        # Verificar se mapeamento foi bem-sucedido
        if labels_binary['target'].isna().any():
            logger.warning("Alguns labels não foram mapeados corretamente")
            logger.info(f"Labels únicos: {labels_binary['label'].unique()}")
            logger.info(f"Tipo dos labels: {labels_binary['label'].dtype}")
            # Remover linhas com mapeamento falho
            labels_binary = labels_binary.dropna(subset=['target'])
        
        # Converter target para int
        labels_binary['target'] = labels_binary['target'].astype(int)
        
        # Estatísticas da distribuição
        distribution = labels_binary['target'].value_counts().sort_index()
        logger.info(f"Distribuição do target binário:")
        logger.info(f"  Sell (0): {distribution.get(0, 0)} ({distribution.get(0, 0)/len(labels_binary)*100:.1f}%)")
        logger.info(f"  Buy (1): {distribution.get(1, 0)} ({distribution.get(1, 0)/len(labels_binary)*100:.1f}%)")
        
        return labels_binary
    
    def unify_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Unifica datasets de todos os símbolos.
        
        Returns:
            Tuple com (features_unified, labels_unified)
        """
        logger.info("Iniciando unificação de datasets...")
        
        all_features = []
        all_labels = []
        
        for symbol in self.symbols:
            try:
                # Carregar dados do símbolo
                features, labels = self.load_symbol_data(symbol)
                
                # Atualizar estatísticas
                self.stats['original_samples'] += len(labels)
                self.stats['symbols_distribution'][symbol] = len(labels)
                
                # Filtrar Hold
                labels_filtered = self.filter_hold_labels(labels)
                self.stats['filtered_samples'] += len(labels_filtered)
                
                # Criar target binário
                labels_binary = self.create_binary_target(labels_filtered)
                
                # Alinhar features com labels filtrados
                common_index = features.index.intersection(labels_binary.index)
                features_aligned = features.loc[common_index]
                labels_aligned = labels_binary.loc[common_index]
                
                logger.info(f"Dados alinhados para {symbol}: {len(common_index)} amostras")
                
                all_features.append(features_aligned)
                all_labels.append(labels_aligned)
                
            except Exception as e:
                logger.error(f"Erro ao processar {symbol}: {e}")
                continue
        
        if not all_features:
            raise ValueError("Nenhum dataset foi carregado com sucesso")
        
        # Concatenar todos os datasets
        logger.info("Concatenando datasets...")
        unified_features = pd.concat(all_features, axis=0, ignore_index=False)
        unified_labels = pd.concat(all_labels, axis=0, ignore_index=False)
        
        # Ordenar por timestamp
        unified_features = unified_features.sort_index()
        unified_labels = unified_labels.sort_index()
        
        # Estatísticas finais
        self.stats['final_samples'] = len(unified_labels)
        self.stats['class_distribution'] = unified_labels['target'].value_counts().to_dict()
        
        logger.info(f"Dataset unificado criado:")
        logger.info(f"  Features: {unified_features.shape}")
        logger.info(f"  Labels: {unified_labels.shape}")
        logger.info(f"  Período: {unified_features.index.min()} a {unified_features.index.max()}")
        
        return unified_features, unified_labels
    
    def split_data(self, features: pd.DataFrame, labels: pd.DataFrame, 
                   test_size: float = 0.2, val_size: float = 0.2, 
                   random_state: int = 42) -> Dict[str, pd.DataFrame]:
        """
        Divide dados em train/validation/test.

        Args:
            features: Features unificadas
            labels: Labels unificados
            test_size: Proporção para teste
            val_size: Proporção para validação (do restante após teste)
            random_state: Seed para reprodutibilidade
            
        Returns:
            Dicionário com splits dos dados
        """
        logger.info("Dividindo dados em train/validation/test...")
        
        # Verificar e remover valores NaN
        logger.info("Verificando valores ausentes...")
        
        # Verificar NaN nas features
        features_nan = features.isnull().sum().sum()
        if features_nan > 0:
            logger.warning(f"Encontrados {features_nan} valores NaN nas features")
            # Preencher apenas colunas numéricas
            numeric_columns = features.select_dtypes(include=[np.number]).columns
            features[numeric_columns] = features[numeric_columns].fillna(features[numeric_columns].median())
        
        # Verificar NaN nos labels
        labels_nan = labels.isnull().sum().sum()
        if labels_nan > 0:
            logger.warning(f"Encontrados {labels_nan} valores NaN nos labels")
            # Remover linhas com NaN no target
            valid_mask = labels['target'].notna()
            features = features[valid_mask]
            labels = labels[valid_mask]
            logger.info(f"Removidas {(~valid_mask).sum()} linhas com NaN no target")
        
        # Verificar se ainda há dados suficientes
        if len(labels) == 0:
            raise ValueError("Nenhum dado válido após remoção de NaN")
        
        logger.info(f"Dados limpos: {len(features)} amostras")
        
        # Primeiro split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            features, labels, test_size=test_size, 
            random_state=random_state, stratify=labels['target']
        )
        
        # Segundo split: train vs val
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, 
            random_state=random_state, stratify=y_temp['target']
        )
        
        splits = {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
        
        # Log das proporções
        total_samples = len(features)
        logger.info(f"Divisão dos dados:")
        logger.info(f"  Train: {len(X_train)} ({len(X_train)/total_samples*100:.1f}%)")
        logger.info(f"  Validation: {len(X_val)} ({len(X_val)/total_samples*100:.1f}%)")
        logger.info(f"  Test: {len(X_test)} ({len(X_test)/total_samples*100:.1f}%)")
        
        return splits
    
    def save_unified_data(self, features: pd.DataFrame, labels: pd.DataFrame, 
                         output_dir: str = "data/unified") -> None:
        """
        Salva dados unificados.
        
        Args:
            features: Features unificadas
            labels: Labels unificados
            output_dir: Diretório de saída
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Salvar features
        features_path = output_path / "unified_features.parquet"
        features.to_parquet(features_path)
        logger.info(f"Features salvas em: {features_path}")
        
        # Salvar labels
        labels_path = output_path / "unified_labels.parquet"
        labels.to_parquet(labels_path)
        logger.info(f"Labels salvas em: {labels_path}")
        
        # Salvar estatísticas
        stats_path = output_path / "unification_stats.yaml"
        with open(stats_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.stats, f, default_flow_style=False)
        logger.info(f"Estatísticas salvas em: {stats_path}")
    
    def get_feature_groups(self, features: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Agrupa features por categoria para especialistas.
        
        Args:
            features: DataFrame de features
            
        Returns:
            Dicionário com grupos de features
        """
        feature_names = [col for col in features.columns if col != 'symbol']
        
        groups = {
            'breakout': [],
            'trend': [],
            'all': feature_names
        }
        
        # Features para Breakout Expert
        breakout_patterns = ['squeeze', 'momentum', 'volatility', 'volume', 'bb_', 'kc_']
        for pattern in breakout_patterns:
            groups['breakout'].extend([f for f in feature_names if pattern in f.lower()])
        
        # Features para Trend Expert
        trend_patterns = ['trend', 'ema', 'sma', 'macd', 'adx', 'regime', 'slope']
        for pattern in trend_patterns:
            groups['trend'].extend([f for f in feature_names if pattern in f.lower()])
        
        # Remover duplicatas
        groups['breakout'] = list(set(groups['breakout']))
        groups['trend'] = list(set(groups['trend']))
        
        logger.info(f"Grupos de features criados:")
        logger.info(f"  Breakout: {len(groups['breakout'])} features")
        logger.info(f"  Trend: {len(groups['trend'])} features")
        logger.info(f"  Total: {len(groups['all'])} features")
        
        return groups

def main():
    """
    Função principal para testar a unificação de dados.
    """
    try:
        # Criar unificador
        unifier = DataUnifier()
        
        # Unificar datasets
        features, labels = unifier.unify_datasets()
        
        # Dividir dados
        splits = unifier.split_data(features, labels)
        
        # Obter grupos de features
        feature_groups = unifier.get_feature_groups(features)
        
        # Salvar dados unificados
        unifier.save_unified_data(features, labels)
        
        logger.info(" Unificação de dados concluída com sucesso!")
        
    except Exception as e:
        logger.error(f" Erro na unificação de dados: {e}")
        raise

if __name__ == "__main__":
    main()