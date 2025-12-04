#!/usr/bin/env python3
"""
APEX-Lite Purged K-Fold Cross-Validation Module

Este módulo implementa validação cruzada com purging e embargo:
- Purged K-Fold para evitar data leakage
- Embargo de 60 minutos entre train/test
- Purging para remover overlap temporal
- Específico para dados de séries temporais financeiras

Autor: APEX-Lite Team
Data: 2025-01-15
"""

import pandas as pd
import numpy as np
from typing import Iterator, Tuple, List, Optional
import logging
from datetime import datetime, timedelta
from sklearn.model_selection import BaseCrossValidator

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PurgedKFold(BaseCrossValidator):
    """
    Purged K-Fold Cross-Validation para séries temporais financeiras.
    
    Esta implementação evita data leakage através de:
    1. Purging: Remove amostras que podem ter overlap temporal
    2. Embargo: Adiciona gap temporal entre treino e teste
    3. Ordenação temporal: Respeita ordem cronológica dos dados
    
    Baseado no trabalho de Marcos López de Prado em "Advances in Financial Machine Learning".
    """
    
    def __init__(self, n_splits: int = 5, embargo_minutes: int = 60, 
                 purge_minutes: int = 30, test_size: float = 0.2):
        """
        Inicializa Purged K-Fold.
        
        Args:
            n_splits: Número de folds
            embargo_minutes: Minutos de embargo entre train/test
            purge_minutes: Minutos de purging para remover overlap
            test_size: Proporção do conjunto de teste
        """
        self.n_splits = n_splits
        self.embargo_minutes = embargo_minutes
        self.purge_minutes = purge_minutes
        self.test_size = test_size
        
        logger.info(f"PurgedKFold inicializado:")
        logger.info(f"  n_splits: {n_splits}")
        logger.info(f"  embargo_minutes: {embargo_minutes}")
        logger.info(f"  purge_minutes: {purge_minutes}")
        logger.info(f"  test_size: {test_size}")
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Retorna número de splits."""
        return self.n_splits
    
    def split(self, X: pd.DataFrame, y: pd.DataFrame = None, 
              groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Gera índices para splits com purging e embargo.
        
        Args:
            X: Features com índice temporal
            y: Labels (opcional)
            groups: Grupos (não usado)
            
        Yields:
            Tuple com (train_indices, test_indices)
        """
        if not isinstance(X.index, pd.DatetimeIndex):
            raise ValueError("X deve ter DatetimeIndex para Purged K-Fold")
        
        # Ordenar por timestamp
        sorted_indices = X.index.argsort()
        timestamps = X.index[sorted_indices]
        
        n_samples = len(X)
        test_size_samples = int(n_samples * self.test_size)
        
        logger.info(f"Iniciando Purged K-Fold:")
        logger.info(f"  Total de amostras: {n_samples}")
        logger.info(f"  Tamanho do teste: {test_size_samples}")
        logger.info(f"  Período: {timestamps[0]} a {timestamps[-1]}")
        
        for fold in range(self.n_splits):
            # Calcular índices do conjunto de teste
            test_start_idx = fold * (n_samples // self.n_splits)
            test_end_idx = min(test_start_idx + test_size_samples, n_samples)
            
            if test_end_idx >= n_samples:
                logger.warning(f"Fold {fold}: Não há amostras suficientes para teste")
                continue
            
            # Índices do conjunto de teste
            test_indices = sorted_indices[test_start_idx:test_end_idx]
            test_timestamps = timestamps[test_start_idx:test_end_idx]
            
            # Aplicar purging e embargo
            train_indices = self._get_purged_train_indices(
                sorted_indices, timestamps, test_timestamps, fold
            )
            
            if len(train_indices) == 0:
                logger.warning(f"Fold {fold}: Nenhum índice de treino após purging")
                continue
            
            logger.info(f"Fold {fold}:")
            logger.info(f"  Train: {len(train_indices)} amostras")
            logger.info(f"  Test: {len(test_indices)} amostras")
            logger.info(f"  Test period: {test_timestamps[0]} a {test_timestamps[-1]}")
            
            yield train_indices, test_indices
    
    def _get_purged_train_indices(self, sorted_indices: np.ndarray, 
                                 timestamps: pd.DatetimeIndex,
                                 test_timestamps: pd.DatetimeIndex,
                                 fold: int) -> np.ndarray:
        """
        Obtém índices de treino com purging e embargo.
        
        Args:
            sorted_indices: Índices ordenados por tempo
            timestamps: Timestamps ordenados
            test_timestamps: Timestamps do conjunto de teste
            fold: Número do fold atual
            
        Returns:
            Array com índices de treino purged
        """
        test_start_time = test_timestamps[0]
        test_end_time = test_timestamps[-1]
        
        # Calcular tempos de purging e embargo
        embargo_delta = timedelta(minutes=self.embargo_minutes)
        purge_delta = timedelta(minutes=self.purge_minutes)
        
        # Definir janelas de exclusão
        # Antes do teste: purge + embargo
        exclude_before_start = test_start_time - purge_delta - embargo_delta
        exclude_before_end = test_start_time
        
        # Depois do teste: embargo + purge
        exclude_after_start = test_end_time
        exclude_after_end = test_end_time + embargo_delta + purge_delta
        
        # Selecionar índices de treino
        train_mask = np.ones(len(timestamps), dtype=bool)
        
        # Excluir período de teste
        test_mask = (timestamps >= test_start_time) & (timestamps <= test_end_time)
        train_mask &= ~test_mask
        
        # Excluir período antes do teste (purge + embargo)
        before_mask = (timestamps >= exclude_before_start) & (timestamps < exclude_before_end)
        train_mask &= ~before_mask
        
        # Excluir período depois do teste (embargo + purge)
        after_mask = (timestamps > exclude_after_start) & (timestamps <= exclude_after_end)
        train_mask &= ~after_mask
        
        train_indices = sorted_indices[train_mask]
        
        # Log de debug
        excluded_before = np.sum(before_mask)
        excluded_after = np.sum(after_mask)
        excluded_test = np.sum(test_mask)
        
        logger.debug(f"Fold {fold} - Exclusões:")
        logger.debug(f"  Teste: {excluded_test}")
        logger.debug(f"  Antes (purge+embargo): {excluded_before}")
        logger.debug(f"  Depois (embargo+purge): {excluded_after}")
        logger.debug(f"  Total excluído: {excluded_before + excluded_after + excluded_test}")
        
        return train_indices
    
    def get_fold_stats(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Retorna estatísticas dos folds.
        
        Args:
            X: Features com índice temporal
            
        Returns:
            DataFrame com estatísticas de cada fold
        """
        stats = []
        
        for fold, (train_idx, test_idx) in enumerate(self.split(X)):
            train_timestamps = X.index[train_idx]
            test_timestamps = X.index[test_idx]
            
            fold_stats = {
                'fold': fold,
                'train_samples': len(train_idx),
                'test_samples': len(test_idx),
                'train_start': train_timestamps.min(),
                'train_end': train_timestamps.max(),
                'test_start': test_timestamps.min(),
                'test_end': test_timestamps.max(),
                'train_duration_hours': (train_timestamps.max() - train_timestamps.min()).total_seconds() / 3600,
                'test_duration_hours': (test_timestamps.max() - test_timestamps.min()).total_seconds() / 3600
            }
            
            stats.append(fold_stats)
        
        return pd.DataFrame(stats)

class TimeSeriesSplit:
    """
    Time Series Split simples para validação temporal.
    
    Alternativa mais simples ao PurgedKFold quando não há necessidade
    de purging complexo.
    """
    
    def __init__(self, n_splits: int = 5, test_size: float = 0.2, 
                 gap_minutes: int = 60):
        """
        Inicializa Time Series Split.
        
        Args:
            n_splits: Número de splits
            test_size: Proporção do conjunto de teste
            gap_minutes: Gap em minutos entre train/test
        """
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap_minutes = gap_minutes
    
    def split(self, X: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Gera splits temporais simples.
        
        Args:
            X: Features com índice temporal
            
        Yields:
            Tuple com (train_indices, test_indices)
        """
        if not isinstance(X.index, pd.DatetimeIndex):
            raise ValueError("X deve ter DatetimeIndex")
        
        n_samples = len(X)
        test_size_samples = int(n_samples * self.test_size)
        
        for i in range(self.n_splits):
            # Calcular split point
            split_point = int(n_samples * (i + 1) / (self.n_splits + 1))
            
            # Train: do início até split_point
            train_end = split_point
            train_indices = np.arange(0, train_end)
            
            # Gap
            gap_samples = int(self.gap_minutes / ((X.index[1] - X.index[0]).total_seconds() / 60))
            
            # Test: após gap
            test_start = train_end + gap_samples
            test_end = min(test_start + test_size_samples, n_samples)
            
            if test_end > n_samples or test_start >= n_samples:
                continue
            
            test_indices = np.arange(test_start, test_end)
            
            yield train_indices, test_indices

def cross_validate_with_purged_kfold(model, X: pd.DataFrame, y: pd.DataFrame,
                                    cv: PurgedKFold, scoring: str = 'roc_auc') -> dict:
    """
    Executa validação cruzada com Purged K-Fold.
    
    Args:
        model: Modelo a ser validado
        X: Features
        y: Labels
        cv: Objeto PurgedKFold
        scoring: Métrica de avaliação
        
    Returns:
        Dicionário com resultados da validação cruzada
    """
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
    
    scores = []
    fold_results = []
    
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        # Dividir dados
        X_train_fold = X.iloc[train_idx]
        X_test_fold = X.iloc[test_idx]
        y_train_fold = y.iloc[train_idx]
        y_test_fold = y.iloc[test_idx]
        
        # Treinar modelo
        model.fit(X_train_fold, y_train_fold)
        
        # Predições
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test_fold)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test_fold)
            y_pred_proba = None
        
        # Calcular métricas
        if scoring == 'roc_auc' and y_pred_proba is not None:
            score = roc_auc_score(y_test_fold, y_pred_proba)
        elif scoring == 'accuracy':
            score = accuracy_score(y_test_fold, y_pred)
        elif scoring == 'f1':
            score = f1_score(y_test_fold, y_pred)
        else:
            score = accuracy_score(y_test_fold, y_pred)
        
        scores.append(score)
        
        fold_result = {
            'fold': fold,
            'score': score,
            'train_samples': len(train_idx),
            'test_samples': len(test_idx)
        }
        fold_results.append(fold_result)
        
        logger.info(f"Fold {fold}: {scoring} = {score:.4f}")
    
    results = {
        'scores': scores,
        'mean_score': np.mean(scores),
        'std_score': np.std(scores),
        'fold_results': fold_results
    }
    
    logger.info(f"Validação cruzada concluída:")
    logger.info(f"  {scoring}: {results['mean_score']:.4f} ± {results['std_score']:.4f}")
    
    return results

def main():
    """
    Função principal para testar Purged K-Fold.
    """
    try:
        # Criar dados de exemplo
        dates = pd.date_range('2024-01-01', periods=1000, freq='1min')
        X = pd.DataFrame({
            'feature1': np.random.randn(1000),
            'feature2': np.random.randn(1000)
        }, index=dates)
        
        y = pd.Series(np.random.randint(0, 2, 1000), index=dates)
        
        # Testar Purged K-Fold
        cv = PurgedKFold(n_splits=5, embargo_minutes=60, purge_minutes=30)
        
        # Obter estatísticas dos folds
        stats = cv.get_fold_stats(X)
        print("\nEstatísticas dos folds:")
        print(stats)
        
        logger.info(" Teste do Purged K-Fold concluído")
        
    except Exception as e:
        logger.error(f" Erro no teste: {e}")
        raise

if __name__ == "__main__":
    main()