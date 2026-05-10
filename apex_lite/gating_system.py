#!/usr/bin/env python3
"""
APEX-Lite Gating System Module

Este módulo implementa o sistema de gating para combinar especialistas:
- Usa Logistic Regression com regularização L2
- Combina probabilidades dos especialistas (Breakout + Trend)
- Adiciona features de contexto de mercado
- Produz decisão final calibrada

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

# Scikit-learn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, classification_report, confusion_matrix,
    brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class GatingSystem:
    """
    Sistema de gating para combinar especialistas usando Logistic Regression.
    
    Funcionalidades:
    - Combina probabilidades dos especialistas Breakout e Trend
    - Adiciona features de contexto de mercado
    - Usa LogReg L2 para decisão final
    - Calibra probabilidades finais
    - Avalia performance do ensemble
    """
    
    def __init__(self, config_path: str = "configs/training.yaml"):
        """
        Inicializa o sistema de gating.
        
        Args:
            config_path: Caminho para configuração de treinamento
        """
        self.config = self._load_config(config_path)
        self.gating_config = self.config['gating']
        self.model_params = self.gating_config['params']
        
        # Modelo e calibrador
        self.model = None
        self.calibrated_model = None
        self.scaler = StandardScaler()
        
        # Features do gating
        self.gating_features = []
        
        # Métricas de treinamento
        self.training_metrics = {}
        self.validation_metrics = {}
        
        # Coeficientes do modelo
        self.feature_coefficients = None
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configuração de treinamento."""
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def create_gating_features(self, X: pd.DataFrame, 
                              breakout_proba: np.ndarray,
                              trend_proba: np.ndarray) -> pd.DataFrame:
        """
        Cria features para o sistema de gating.
        
        Args:
            X: Features originais
            breakout_proba: Probabilidades do Breakout Expert
            trend_proba: Probabilidades do Trend Expert
            
        Returns:
            DataFrame com features do gating
        """
        logger.info("Criando features para sistema de gating...")
        
        gating_features = pd.DataFrame(index=X.index)
        
        # 1. Probabilidades dos especialistas
        gating_features['breakout_proba'] = breakout_proba
        gating_features['trend_proba'] = trend_proba
        
        # 2. Combinações das probabilidades
        gating_features['experts_avg'] = (breakout_proba + trend_proba) / 2
        gating_features['experts_max'] = np.maximum(breakout_proba, trend_proba)
        gating_features['experts_min'] = np.minimum(breakout_proba, trend_proba)
        gating_features['experts_diff'] = np.abs(breakout_proba - trend_proba)
        
        # 3. Consenso entre especialistas
        gating_features['experts_consensus'] = 1 - gating_features['experts_diff']
        gating_features['both_bullish'] = ((breakout_proba > 0.5) & (trend_proba > 0.5)).astype(int)
        gating_features['both_bearish'] = ((breakout_proba < 0.5) & (trend_proba < 0.5)).astype(int)
        gating_features['experts_conflict'] = ((breakout_proba > 0.5) & (trend_proba < 0.5) | 
                                             (breakout_proba < 0.5) & (trend_proba > 0.5)).astype(int)
        
        # 4. Features de contexto de mercado (se disponíveis)
        context_features = self._extract_market_context(X)
        for feature_name, feature_values in context_features.items():
            gating_features[feature_name] = feature_values
        
        # 5. Features de confiança
        gating_features['breakout_confidence'] = np.abs(breakout_proba - 0.5) * 2
        gating_features['trend_confidence'] = np.abs(trend_proba - 0.5) * 2
        gating_features['avg_confidence'] = (gating_features['breakout_confidence'] + 
                                           gating_features['trend_confidence']) / 2
        
        logger.info(f"Features de gating criadas: {gating_features.shape}")
        logger.info(f"Colunas: {list(gating_features.columns)}")
        
        self.gating_features = list(gating_features.columns)
        return gating_features
    
    def _extract_market_context(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Extrai features de contexto de mercado.
        
        Args:
            X: Features originais
            
        Returns:
            Dicionário com features de contexto
        """
        context = {}
        
        # Tentar extrair features de regime de mercado
        regime_features = [col for col in X.columns if 'regime' in col.lower()]
        if regime_features:
            # Usar primeira feature de regime encontrada
            context['market_regime'] = X[regime_features[0]].values
        else:
            # Criar regime simples baseado em volatilidade
            vol_features = [col for col in X.columns if 'volatility' in col.lower() or 'atr' in col.lower()]
            if vol_features:
                vol_values = X[vol_features[0]].values
                vol_median = np.median(vol_values)
                context['market_regime'] = (vol_values > vol_median).astype(int)
            else:
                context['market_regime'] = np.zeros(len(X))
        
        # Tentar extrair features de volatilidade
        vol_features = [col for col in X.columns if 'volatility' in col.lower()]
        if vol_features:
            vol_values = X[vol_features[0]].values
            vol_q75 = np.percentile(vol_values, 75)
            context['volatility_regime'] = (vol_values > vol_q75).astype(int)
        else:
            context['volatility_regime'] = np.zeros(len(X))
        
        # Features de momentum geral
        momentum_features = [col for col in X.columns if 'momentum' in col.lower() or 'rsi' in col.lower()]
        if momentum_features:
            momentum_values = X[momentum_features[0]].values
            context['momentum_strength'] = (momentum_values > np.median(momentum_values)).astype(int)
        else:
            context['momentum_strength'] = np.zeros(len(X))
        
        return context
    
    def prepare_data(self, X: pd.DataFrame, 
                    breakout_proba: np.ndarray,
                    trend_proba: np.ndarray,
                    y: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara dados para treinamento do sistema de gating.
        
        Args:
            X: Features originais
            breakout_proba: Probabilidades do Breakout Expert
            trend_proba: Probabilidades do Trend Expert
            y: Labels
            
        Returns:
            Tuple com (X_gating, y_prepared)
        """
        logger.info("Preparando dados para sistema de gating...")
        
        # Criar features de gating
        X_gating = self.create_gating_features(X, breakout_proba, trend_proba)
        
        # Preparar target
        y_prepared = y['target'].copy()
        
        # Verificar dados
        logger.info(f"Dados preparados:")
        logger.info(f"  Features de gating: {X_gating.shape}")
        logger.info(f"  Target: {y_prepared.shape}")
        logger.info(f"  Distribuição target: {y_prepared.value_counts().to_dict()}")
        
        # Verificar valores ausentes
        missing_features = X_gating.isnull().sum()
        if missing_features.sum() > 0:
            logger.warning(f"Features com valores ausentes: {missing_features[missing_features > 0].to_dict()}")
            X_gating = X_gating.fillna(X_gating.median())
        
        return X_gating, y_prepared
    
    def train(self, X: pd.DataFrame,
              breakout_proba_train: np.ndarray, trend_proba_train: np.ndarray,
              breakout_proba_val: np.ndarray, trend_proba_val: np.ndarray,
              y_train: pd.DataFrame, y_val: pd.DataFrame,
              X_val: pd.DataFrame) -> None:
        """
        Treina o sistema de gating.
        
        Args:
            X: Features de treinamento
            breakout_proba_train: Probabilidades Breakout (treino)
            trend_proba_train: Probabilidades Trend (treino)
            breakout_proba_val: Probabilidades Breakout (validação)
            trend_proba_val: Probabilidades Trend (validação)
            y_train: Labels de treinamento
            y_val: Labels de validação
            X_val: Features de validação
        """
        logger.info("Iniciando treinamento do sistema de gating...")
        
        # Preparar dados de treinamento
        X_gating_train, y_train_prep = self.prepare_data(
            X, breakout_proba_train, trend_proba_train, y_train
        )
        
        # Preparar dados de validação
        X_gating_val, y_val_prep = self.prepare_data(
            X_val, breakout_proba_val, trend_proba_val, y_val
        )
        
        # Escalar features
        X_gating_train_scaled = self.scaler.fit_transform(X_gating_train)
        X_gating_val_scaled = self.scaler.transform(X_gating_val)
        
        # Criar e treinar modelo
        self.model = LogisticRegression(**self.model_params)
        self.model.fit(X_gating_train_scaled, y_train_prep)
        
        logger.info("Treinamento do gating concluído")
        
        # Calcular coeficientes
        self.feature_coefficients = pd.DataFrame({
            'feature': self.gating_features,
            'coefficient': self.model.coef_[0]
        }).sort_values('coefficient', key=abs, ascending=False)
        
        logger.info("Coeficientes do modelo de gating:")
        for idx, row in self.feature_coefficients.iterrows():
            logger.info(f"  {row['feature']}: {row['coefficient']:.4f}")
        
        # Avaliar no conjunto de treinamento
        train_pred = self.model.predict(X_gating_train_scaled)
        train_proba = self.model.predict_proba(X_gating_train_scaled)[:, 1]
        
        self.training_metrics = self._calculate_metrics(
            y_train_prep, train_pred, train_proba, "Training"
        )
        
        # Avaliar no conjunto de validação
        val_pred = self.model.predict(X_gating_val_scaled)
        val_proba = self.model.predict_proba(X_gating_val_scaled)[:, 1]
        
        self.validation_metrics = self._calculate_metrics(
            y_val_prep, val_pred, val_proba, "Validation"
        )
        
        # Calibrar probabilidades nos dados de TREINO com cv=3
        # O cv=3 internamente divide o treino em folds para evitar overfitting
        # Calibrar na validacao e data leakage - inflaciona metricas artificialmente
        logger.info("Calibrando probabilidades do gating com dados de treino (cv=3)...")
        self.calibrated_model = CalibratedClassifierCV(
            self.model, method='isotonic', cv=3
        )
        self.calibrated_model.fit(X_gating_train_scaled, y_train_prep)
        
        logger.info("✓ Sistema de gating treinado com sucesso!")
    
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
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_proba),
            'brier_score': brier_score_loss(y_true, y_proba)
        }
        
        logger.info(f"Métricas {dataset_name}:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def predict(self, X: pd.DataFrame, 
               breakout_proba: np.ndarray,
               trend_proba: np.ndarray,
               use_calibrated: bool = True) -> np.ndarray:
        """
        Faz predições com o sistema de gating.
        
        Args:
            X: Features originais
            breakout_proba: Probabilidades do Breakout Expert
            trend_proba: Probabilidades do Trend Expert
            use_calibrated: Se usar modelo calibrado
            
        Returns:
            Array com predições
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Criar features de gating
        X_gating = self.create_gating_features(X, breakout_proba, trend_proba)
        X_gating = X_gating.fillna(X_gating.median())
        
        # Escalar features
        X_gating_scaled = self.scaler.transform(X_gating)
        
        # Escolher modelo
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        return model.predict(X_gating_scaled)
    
    def predict_proba(self, X: pd.DataFrame, 
                     breakout_proba: np.ndarray,
                     trend_proba: np.ndarray,
                     use_calibrated: bool = True) -> np.ndarray:
        """
        Faz predições de probabilidade com o sistema de gating.
        
        Args:
            X: Features originais
            breakout_proba: Probabilidades do Breakout Expert
            trend_proba: Probabilidades do Trend Expert
            use_calibrated: Se usar modelo calibrado
            
        Returns:
            Array com probabilidades
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Criar features de gating
        X_gating = self.create_gating_features(X, breakout_proba, trend_proba)
        X_gating = X_gating.fillna(X_gating.median())
        
        # Escalar features
        X_gating_scaled = self.scaler.transform(X_gating)
        
        # Escolher modelo
        model = self.calibrated_model if use_calibrated and self.calibrated_model else self.model
        
        return model.predict_proba(X_gating_scaled)[:, 1]
    
    def save_model(self, filepath: str) -> None:
        """
        Salva o sistema de gating.
        
        Args:
            filepath: Caminho para salvar o modelo
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        model_data = {
            'model': self.model,
            'calibrated_model': self.calibrated_model,
            'scaler': self.scaler,
            'gating_features': self.gating_features,
            'feature_coefficients': self.feature_coefficients,
            'training_metrics': self.training_metrics,
            'validation_metrics': self.validation_metrics,
            'config': self.gating_config,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Sistema de gating salvo em: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Carrega sistema de gating salvo.
        
        Args:
            filepath: Caminho do modelo salvo
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.calibrated_model = model_data['calibrated_model']
        self.scaler = model_data['scaler']
        self.gating_features = model_data['gating_features']
        self.feature_coefficients = model_data['feature_coefficients']
        self.training_metrics = model_data['training_metrics']
        self.validation_metrics = model_data['validation_metrics']
        
        logger.info(f"Sistema de gating carregado de: {filepath}")
    
    def get_feature_coefficients(self) -> pd.DataFrame:
        """
        Retorna coeficientes das features.
        
        Returns:
            DataFrame com coeficientes
        """
        if self.feature_coefficients is None:
            raise ValueError("Modelo não foi treinado")
        
        return self.feature_coefficients
    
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
    
    def analyze_expert_contribution(self, X: pd.DataFrame,
                                   breakout_proba: np.ndarray,
                                   trend_proba: np.ndarray) -> pd.DataFrame:
        """
        Analisa contribuição de cada especialista.
        
        Args:
            X: Features originais
            breakout_proba: Probabilidades do Breakout Expert
            trend_proba: Probabilidades do Trend Expert
            
        Returns:
            DataFrame com análise de contribuição
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        # Obter probabilidade final
        final_proba = self.predict_proba(X, breakout_proba, trend_proba)
        
        # Criar análise
        analysis = pd.DataFrame({
            'timestamp': X.index,
            'breakout_proba': breakout_proba,
            'trend_proba': trend_proba,
            'final_proba': final_proba,
            'experts_consensus': 1 - np.abs(breakout_proba - trend_proba),
            'gating_adjustment': final_proba - (breakout_proba + trend_proba) / 2,
            'dominant_expert': np.where(breakout_proba > trend_proba, 'Breakout', 'Trend')
        })
        
        return analysis

def main():
    """
    Função principal para testar o sistema de gating.
    """
    try:
        # Criar sistema de gating
        gating = GatingSystem()
        
        logger.info(" Sistema de gating inicializado com sucesso!")
        logger.info(f"Configuração: {gating.gating_config}")
        
    except Exception as e:
        logger.error(f" Erro ao inicializar sistema de gating: {e}")
        raise

if __name__ == "__main__":
    main()