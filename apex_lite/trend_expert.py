#!/usr/bin/env python3
"""
APEX-Lite Trend Expert Module

Este módulo implementa o especialista em tendências:
- Focado em features de trend/regime
- Usa LightGBM para classificação binária
- Especializado em detectar direção e força da tendência
- Otimizado para sinais de continuação de tendência

Autor: APEX-Lite Team
Data: 2025-01-15
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple, Any
import yaml
import joblib
from datetime import datetime

# LightGBM
import lightgbm as lgb
from lightgbm import LGBMClassifier

# Scikit-learn
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, classification_report, confusion_matrix
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TrendExpert:
    """
    Especialista em detecção de tendências usando LightGBM.
    
    Funcionalidades:
    - Treina modelo LGBM focado em features de trend/regime
    - Detecta padrões de continuação e reversão de tendência
    - Calibra probabilidades para melhor confiabilidade
    - Avalia performance com métricas específicas
    """
    
    def __init__(self, config_path: str = "configs/training.yaml"):
        """
        Inicializa o Trend Expert.
        
        Args:
            config_path: Caminho para configuração de treinamento
        """
        self.config = self._load_config(config_path)
        self.expert_config = self.config['experts']['trend']
        self.model_params = self.expert_config['params']
        
        # Modelo e calibrador
        self.model = None
        self.calibrated_model = None
        self.feature_importance = None
        self.feature_names = None
        # Limite global de features (padrão 30)
        self.top_k = self.config.get('feature_selection', {}).get('top_k', 30)
        
        # Métricas de treinamento
        self.training_metrics = {}
        self.validation_metrics = {}
        
        # Features específicas de trend
        self.trend_features = []
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configuração de treinamento."""
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def select_trend_features(self, features: pd.DataFrame) -> List[str]:
        """
        Seleciona features específicas para trend.
        
        Args:
            features: DataFrame com todas as features
            
        Returns:
            Lista de nomes de features selecionadas
        """
        all_features = [col for col in features.columns if col != 'symbol']
        
        # Padrões de features para trend
        trend_patterns = [
            'trend',       # Features de tendência
            'ema',         # Exponential Moving Averages
            'sma',         # Simple Moving Averages
            'macd',        # MACD
            'adx',         # Average Directional Index
            'regime',      # Features de regime de mercado
            'slope',       # Features de inclinação
            'dmi',         # Directional Movement Index
            'psar',        # Parabolic SAR
            'ichimoku',    # Ichimoku
            'supertrend',  # SuperTrend
            'vortex',      # Vortex Indicator
            'aroon',       # Aroon
            'trix',        # TRIX
            'dpo',         # Detrended Price Oscillator
            'cmo',         # Chande Momentum Oscillator
            'roc',         # Rate of Change
            'mom',         # Momentum
            'ppo'          # Percentage Price Oscillator
        ]
        
        selected_features = []
        
        for pattern in trend_patterns:
            matching_features = [f for f in all_features if pattern.lower() in f.lower()]
            selected_features.extend(matching_features)
            
            if matching_features:
                logger.info(f"Padrão '{pattern}': {len(matching_features)} features")
        
        # Remover duplicatas e manter ordem
        selected_features = list(dict.fromkeys(selected_features))
        
        logger.info(f"Total de features selecionadas para Trend Expert: {len(selected_features)}")
        
        # Se não encontrou features específicas, usar todas
        if not selected_features:
            logger.warning("Nenhuma feature específica encontrada, usando todas")
            selected_features = all_features
        
        self.trend_features = selected_features
        return selected_features
    
    def prepare_data(self, X: pd.DataFrame, y: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara dados para treinamento do Trend Expert.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Tuple com (X_prepared, y_prepared)
        """
        logger.info("Preparando dados para Trend Expert...")
        
        # Selecionar features específicas
        selected_features = self.select_trend_features(X)
        # Impor limite máximo de features
        if len(selected_features) > self.top_k:
            logger.info(f"Aplicando limite de top_k={self.top_k} (antes: {len(selected_features)})")
            selected_features = selected_features[:self.top_k]
        X_selected = X[selected_features].copy()
        
        # Preparar target
        y_prepared = y['target'].copy()
        
        # Verificar dados
        logger.info(f"Dados preparados:")
        logger.info(f"  Features: {X_selected.shape}")
        logger.info(f"  Target: {y_prepared.shape}")
        logger.info(f"  Distribuição target: {y_prepared.value_counts().to_dict()}")
        
        # Verificar valores ausentes
        missing_features = X_selected.isnull().sum()
        if missing_features.sum() > 0:
            logger.warning(f"Features com valores ausentes: {missing_features[missing_features > 0].to_dict()}")
            # Preencher com mediana
            X_selected = X_selected.fillna(X_selected.median())
        
        self.feature_names = selected_features
        return X_selected, y_prepared
    
    def train(self, X_train: pd.DataFrame, y_train: pd.DataFrame,
              X_val: pd.DataFrame, y_val: pd.DataFrame) -> None:
        """
        Treina o Trend Expert.
        
        Args:
            X_train: Features de treinamento
            y_train: Labels de treinamento
            X_val: Features de validação
            y_val: Labels de validação
        """
        logger.info("Iniciando treinamento do Trend Expert...")
        
        # Preparar dados
        X_train_prep, y_train_prep = self.prepare_data(X_train, y_train)
        X_val_prep, y_val_prep = self.prepare_data(X_val, y_val)
        
        # Treinar com early stopping (se conjunto de validação tem ambas as classes)
        val_classes = y_val_prep.nunique()
        if val_classes > 1:
            # Criar modelo LGBM com early stopping
            self.model = LGBMClassifier(**self.model_params)
            self.model.fit(
                X_train_prep, y_train_prep,
                eval_set=[(X_val_prep, y_val_prep)],
                eval_names=['validation'],
                callbacks=[
                    lgb.early_stopping(self.model_params.get('early_stopping_rounds', 100)),
                    lgb.log_evaluation(period=100)
                ]
            )
        else:
            logger.warning("Conjunto de validação tem apenas uma classe, treinando sem early stopping")
            # Criar modelo sem early_stopping_rounds
            model_params_no_early = self.model_params.copy()
            model_params_no_early.pop('early_stopping_rounds', None)
            self.model = LGBMClassifier(**model_params_no_early)
            self.model.fit(X_train_prep, y_train_prep)
        
        # Log do resultado do treinamento
        if hasattr(self.model, 'best_iteration_') and self.model.best_iteration_ is not None:
            logger.info(f"Treinamento concluído. Best iteration: {self.model.best_iteration_}")
        else:
            logger.info(f"Treinamento concluído. Estimators: {self.model.n_estimators}")
        
        # Calcular feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("Top 10 features mais importantes:")
        for idx, row in self.feature_importance.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Avaliar no conjunto de treinamento
        train_pred = self.model.predict(X_train_prep)
        train_proba = self.model.predict_proba(X_train_prep)[:, 1]
        
        self.training_metrics = self._calculate_metrics(
            y_train_prep, train_pred, train_proba, "Training"
        )
        
        # Avaliar no conjunto de validação
        val_pred = self.model.predict(X_val_prep)
        val_proba = self.model.predict_proba(X_val_prep)[:, 1]
        
        self.validation_metrics = self._calculate_metrics(
            y_val_prep, val_pred, val_proba, "Validation"
        )
        
        # Calibrar probabilidades usando dados de VALIDAÇÃO (evita data leakage)
        logger.info("Calibrando probabilidades com dados de validação...")
        # Criar modelo base sem early stopping para calibração
        base_model_params = self.model_params.copy()
        base_model_params.pop('early_stopping_rounds', None)
        base_model = LGBMClassifier(**base_model_params)
        
        # Calibrar com cv=3 usando dados de VALIDAÇÃO como holdout
        self.calibrated_model = CalibratedClassifierCV(
            base_model, method='isotonic', cv=3
        )
        # Usar dados de validação para calibração (evita usar dados de treino)
        self.calibrated_model.fit(X_val_prep, y_val_prep)
        
        logger.info("✓ Trend Expert treinado com sucesso!")
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                          y_proba: np.ndarray, dataset_name: str) -> Dict[str, float]:
        """
        Calcula métricas de avaliação.
        
        Args:
            y_true: Labels verdadeiros
            y_pred: Predições
            y_proba: Probabilidades
            dataset_name: Nome do dataset para logging
            
        Returns:
            Dicionário com métricas
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Calcular ROC-AUC apenas se há ambas as classes
        if y_true.nunique() > 1:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        else:
            metrics['roc_auc'] = 0.5  # Valor neutro quando só há uma classe
        
        logger.info(f"Métricas {dataset_name}:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def predict(self, X: pd.DataFrame, use_calibrated: bool = True) -> np.ndarray:
        """
        Faz predições com o modelo treinado.
        
        Args:
            X: Features para predição
            use_calibrated: Se usar modelo calibrado
            
        Returns:
            Array com predições
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Preparar dados
        X_prep = X[self.feature_names].fillna(X[self.feature_names].median())
        
        # Escolher modelo
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        return model.predict(X_prep)
    
    def predict_proba(self, X: pd.DataFrame, use_calibrated: bool = True) -> np.ndarray:
        """
        Faz predições de probabilidade com o modelo treinado.
        
        Args:
            X: Features para predição
            use_calibrated: Se usar modelo calibrado
            
        Returns:
            Array com probabilidades
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Preparar dados
        X_prep = X[self.feature_names].fillna(X[self.feature_names].median())
        
        # Escolher modelo
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        return model.predict_proba(X_prep)[:, 1]
    
    def save_model(self, filepath: str) -> None:
        """
        Salva o modelo treinado.
        
        Args:
            filepath: Caminho para salvar o modelo
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        model_data = {
            'model': self.model,
            'calibrated_model': self.calibrated_model,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'training_metrics': self.training_metrics,
            'validation_metrics': self.validation_metrics,
            'config': self.expert_config,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Modelo salvo em: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Carrega modelo salvo.
        
        Args:
            filepath: Caminho do modelo salvo
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.calibrated_model = model_data['calibrated_model']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        self.training_metrics = model_data['training_metrics']
        self.validation_metrics = model_data['validation_metrics']
        
        logger.info(f"Modelo carregado de: {filepath}")
    
    def get_feature_importance(self, top_k: int = 20) -> pd.DataFrame:
        """
        Retorna feature importance.
        
        Args:
            top_k: Número de top features
            
        Returns:
            DataFrame com feature importance
        """
        if self.feature_importance is None:
            raise ValueError("Modelo não foi treinado")
        
        return self.feature_importance.head(top_k)
    
    def get_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Retorna resumo das métricas.
        
        Returns:
            Dicionário com métricas de treino e validação
        """
        return {
            'training': self.training_metrics,
            'validation': self.validation_metrics
        }
    
    def analyze_trend_strength(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Analisa força da tendência baseado nas features.
        
        Args:
            X: Features para análise
            
        Returns:
            DataFrame com análise de força da tendência
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Obter probabilidades
        probas = self.predict_proba(X)
        
        # Criar análise
        analysis = pd.DataFrame({
            'timestamp': X.index,
            'trend_probability': probas,
            'trend_strength': np.where(probas > 0.7, 'Strong', 
                                     np.where(probas > 0.6, 'Moderate', 'Weak')),
            'trend_direction': np.where(probas > 0.5, 'Bullish', 'Bearish'),
            'confidence': np.abs(probas - 0.5) * 2  # Normalizar para 0-1
        })
        
        return analysis

def main():
    """
    Função principal para testar o Trend Expert.
    """
    try:
        # Criar expert
        expert = TrendExpert()
        
        logger.info(" Trend Expert inicializado com sucesso!")
        logger.info(f"Configuração: {expert.expert_config}")
        
    except Exception as e:
        logger.error(f" Erro ao inicializar Trend Expert: {e}")
        raise

if __name__ == "__main__":
    main()