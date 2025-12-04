#!/usr/bin/env python3
"""
APEX-Lite Training Pipeline

Script principal para treinamento do sistema APEX-Lite:
- Unifica datasets (BTC+ETH)
- Treina especialistas (Breakout + Trend)
- Treina sistema de gating
- Avalia performance do ensemble
- Salva modelos treinados

Autor: APEX-Lite Team
Data: 2025-01-15
"""

import sys
import os
from pathlib import Path
import logging
from datetime import datetime
import yaml
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any

# Adicionar diretório raiz do projeto ao sys.path
# Garante que o pacote 'apex_lite' (irmão de 'scripts') seja importável
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Importar módulos do APEX-Lite
from apex_lite.data_unification import DataUnifier
from apex_lite.breakout_expert import BreakoutExpert
from apex_lite.trend_expert import TrendExpert
from apex_lite.gating_system import GatingSystem

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class APEXLiteTrainer:
    """
    Classe principal para treinamento do sistema APEX-Lite.
    
    Funcionalidades:
    - Orquestra todo o pipeline de treinamento
    - Gerencia dados unificados
    - Treina especialistas e sistema de gating
    - Avalia performance do ensemble
    - Salva artefatos de modelos
    """
    
    def __init__(self, config_dir: str = "configs"):
        """
        Inicializa o trainer do APEX-Lite.
        
        Args:
            config_dir: Diretório com arquivos de configuração
        """
        self.config_dir = Path(config_dir)
        self.artifacts_dir = Path("artifacts")
        self.logs_dir = Path("logs")
        
        # Carregar configurações
        self.system_config = self._load_config("system.yaml")
        self.training_config = self._load_config("training.yaml")
        
        # Componentes do sistema
        self.data_unifier = None
        self.breakout_expert = None
        self.trend_expert = None
        self.gating_system = None
        
        # Dados
        self.unified_features = None
        self.unified_labels = None
        self.data_splits = None
        
        # Resultados
        self.training_results = {}
        
        logger.info("APEX-Lite Trainer inicializado")
        
    def _load_config(self, filename: str) -> Dict:
        """Carrega arquivo de configuração."""
        config_path = self.config_dir / filename
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def step_1_unify_data(self) -> None:
        """
        Passo 1: Unificar datasets de BTC e ETH.
        """
        logger.info("=" * 60)
        logger.info("PASSO 1: UNIFICAÇÃO DE DADOS")
        logger.info("=" * 60)
        
        try:
            # Criar unificador
            self.data_unifier = DataUnifier()
            
            # Unificar datasets
            self.unified_features, self.unified_labels = self.data_unifier.unify_datasets()
            
            # Dividir dados
            self.data_splits = self.data_unifier.split_data(
                self.unified_features, 
                self.unified_labels,
                test_size=self.training_config['training']['test_size'],
                val_size=self.training_config['training']['validation_size']
            )
            
            # Salvar dados unificados
            self.data_unifier.save_unified_data(
                self.unified_features, 
                self.unified_labels
            )
            
            # Estatísticas
            stats = {
                'total_samples': len(self.unified_labels),
                'train_samples': len(self.data_splits['X_train']),
                'val_samples': len(self.data_splits['X_val']),
                'test_samples': len(self.data_splits['X_test']),
                'features_count': self.unified_features.shape[1] - 1,  # -1 para coluna symbol
                'class_distribution': self.unified_labels['target'].value_counts().to_dict()
            }
            
            self.training_results['data_unification'] = stats
            
            logger.info("Unificação de dados concluída")
            logger.info(f"Total de amostras: {stats['total_samples']}")
            logger.info(f"Features: {stats['features_count']}")
            
        except Exception as e:
            logger.error(f" Erro na unificação de dados: {e}")
            raise
    
    def step_2_train_breakout_expert(self) -> None:
        """
        Passo 2: Treinar Breakout Expert.
        """
        logger.info("=" * 60)
        logger.info("PASSO 2: TREINAMENTO BREAKOUT EXPERT")
        logger.info("=" * 60)
        
        try:
            # Criar Breakout Expert
            self.breakout_expert = BreakoutExpert()
            
            # Treinar
            self.breakout_expert.train(
                self.data_splits['X_train'],
                self.data_splits['y_train'],
                self.data_splits['X_val'],
                self.data_splits['y_val']
            )
            
            # Salvar modelo
            breakout_model_path = self.artifacts_dir / "breakout_expert.joblib"
            self.breakout_expert.save_model(str(breakout_model_path))
            
            # Armazenar resultados
            self.training_results['breakout_expert'] = {
                'metrics': self.breakout_expert.get_metrics_summary(),
                'feature_count': len(self.breakout_expert.feature_names),
                'model_path': str(breakout_model_path)
            }
            
            logger.info(" Breakout Expert treinado com sucesso")
            
        except Exception as e:
            logger.error(f" Erro no treinamento do Breakout Expert: {e}")
            raise
    
    def step_3_train_trend_expert(self) -> None:
        """
        Passo 3: Treinar Trend Expert.
        """
        logger.info("=" * 60)
        logger.info("PASSO 3: TREINAMENTO TREND EXPERT")
        logger.info("=" * 60)
        
        try:
            # Criar Trend Expert
            self.trend_expert = TrendExpert()
            
            # Treinar
            self.trend_expert.train(
                self.data_splits['X_train'],
                self.data_splits['y_train'],
                self.data_splits['X_val'],
                self.data_splits['y_val']
            )
            
            # Salvar modelo
            trend_model_path = self.artifacts_dir / "trend_expert.joblib"
            self.trend_expert.save_model(str(trend_model_path))
            
            # Armazenar resultados
            self.training_results['trend_expert'] = {
                'metrics': self.trend_expert.get_metrics_summary(),
                'feature_count': len(self.trend_expert.feature_names),
                'model_path': str(trend_model_path)
            }
            
            logger.info(" Trend Expert treinado com sucesso")
            
        except Exception as e:
            logger.error(f" Erro no treinamento do Trend Expert: {e}")
            raise
    
    def step_4_train_gating_system(self) -> None:
        """
        Passo 4: Treinar sistema de gating.
        """
        logger.info("=" * 60)
        logger.info("PASSO 4: TREINAMENTO SISTEMA DE GATING")
        logger.info("=" * 60)
        
        try:
            # Obter probabilidades dos especialistas
            logger.info("Obtendo probabilidades dos especialistas...")
            
            # Probabilidades de treinamento
            breakout_proba_train = self.breakout_expert.predict_proba(
                self.data_splits['X_train'], use_calibrated=False
            )
            trend_proba_train = self.trend_expert.predict_proba(
                self.data_splits['X_train'], use_calibrated=False
            )
            
            # Probabilidades de validação
            breakout_proba_val = self.breakout_expert.predict_proba(
                self.data_splits['X_val'], use_calibrated=False
            )
            trend_proba_val = self.trend_expert.predict_proba(
                self.data_splits['X_val'], use_calibrated=False
            )
            
            # Criar sistema de gating
            self.gating_system = GatingSystem()
            
            # Treinar
            self.gating_system.train(
                self.data_splits['X_train'],
                breakout_proba_train, trend_proba_train,
                breakout_proba_val, trend_proba_val,
                self.data_splits['y_train'], self.data_splits['y_val'],
                self.data_splits['X_val']
            )
            
            # Salvar modelo
            gating_model_path = self.artifacts_dir / "gating_system.joblib"
            self.gating_system.save_model(str(gating_model_path))
            
            # Armazenar resultados
            self.training_results['gating_system'] = {
                'metrics': self.gating_system.get_metrics_summary(),
                'feature_count': len(self.gating_system.gating_features),
                'model_path': str(gating_model_path)
            }
            
            logger.info(" Sistema de gating treinado com sucesso")
            
        except Exception as e:
            logger.error(f" Erro no treinamento do sistema de gating: {e}")
            raise
    
    def step_5_evaluate_ensemble(self) -> None:
        """
        Passo 5: Avaliar performance do ensemble completo.
        """
        logger.info("=" * 60)
        logger.info("PASSO 5: AVALIAÇÃO DO ENSEMBLE")
        logger.info("=" * 60)
        
        try:
            # Avaliar no conjunto de teste
            X_test = self.data_splits['X_test']
            y_test = self.data_splits['y_test']
            
            # Obter probabilidades dos especialistas
            breakout_proba_test = self.breakout_expert.predict_proba(X_test)
            trend_proba_test = self.trend_expert.predict_proba(X_test)
            
            # Obter probabilidade final do gating
            final_proba_test = self.gating_system.predict_proba(
                X_test, breakout_proba_test, trend_proba_test
            )
            final_pred_test = (final_proba_test > 0.5).astype(int)
            
            # Calcular métricas do ensemble
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, brier_score_loss
            )
            
            ensemble_metrics = {
                'accuracy': accuracy_score(y_test['target'], final_pred_test),
                'precision': precision_score(y_test['target'], final_pred_test, zero_division=0),
                'recall': recall_score(y_test['target'], final_pred_test, zero_division=0),
                'f1_score': f1_score(y_test['target'], final_pred_test, zero_division=0),
                'roc_auc': roc_auc_score(y_test['target'], final_proba_test),
                'brier_score': brier_score_loss(y_test['target'], final_proba_test)
            }
            
            # Comparar com especialistas individuais
            breakout_pred_test = (breakout_proba_test > 0.5).astype(int)
            trend_pred_test = (trend_proba_test > 0.5).astype(int)
            
            breakout_metrics = {
                'accuracy': accuracy_score(y_test['target'], breakout_pred_test),
                'roc_auc': roc_auc_score(y_test['target'], breakout_proba_test)
            }
            
            trend_metrics = {
                'accuracy': accuracy_score(y_test['target'], trend_pred_test),
                'roc_auc': roc_auc_score(y_test['target'], trend_proba_test)
            }
            
            # Armazenar resultados
            self.training_results['ensemble_evaluation'] = {
                'ensemble_metrics': ensemble_metrics,
                'breakout_test_metrics': breakout_metrics,
                'trend_test_metrics': trend_metrics,
                'test_samples': len(y_test)
            }
            
            # Log dos resultados
            logger.info("Métricas do Ensemble (Teste):")
            for metric, value in ensemble_metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
            
            logger.info("\nComparação com especialistas individuais:")
            logger.info(f"Breakout Expert - Accuracy: {breakout_metrics['accuracy']:.4f}, ROC-AUC: {breakout_metrics['roc_auc']:.4f}")
            logger.info(f"Trend Expert - Accuracy: {trend_metrics['accuracy']:.4f}, ROC-AUC: {trend_metrics['roc_auc']:.4f}")
            logger.info(f"Ensemble - Accuracy: {ensemble_metrics['accuracy']:.4f}, ROC-AUC: {ensemble_metrics['roc_auc']:.4f}")
            
            logger.info(" Avaliação do ensemble concluída")
            
        except Exception as e:
            logger.error(f" Erro na avaliação do ensemble: {e}")
            raise
    
    def step_6_save_results(self) -> None:
        """
        Passo 6: Salvar resultados do treinamento.
        """
        logger.info("=" * 60)
        logger.info("PASSO 6: SALVANDO RESULTADOS")
        logger.info("=" * 60)
        
        try:
            # Adicionar metadados
            self.training_results['metadata'] = {
                'timestamp': datetime.now().isoformat(),
                'system_config': self.system_config,
                'training_config': self.training_config,
                'python_version': sys.version,
                'training_duration': 'calculated_separately'
            }
            
            # Salvar resultados
            results_path = self.artifacts_dir / "training_results.yaml"
            with open(results_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.training_results, f, default_flow_style=False)
            
            logger.info(f"Resultados salvos em: {results_path}")
            
            # Criar resumo executivo
            self._create_executive_summary()
            
            logger.info(" Resultados salvos com sucesso")
            
        except Exception as e:
            logger.error(f" Erro ao salvar resultados: {e}")
            raise
    
    def _create_executive_summary(self) -> None:
        """
        Cria resumo executivo do treinamento.
        """
        summary = {
            'APEX-Lite Training Summary': {
                'Status': 'SUCCESS',
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Data': {
                    'Total Samples': self.training_results['data_unification']['total_samples'],
                    'Features': self.training_results['data_unification']['features_count'],
                    'Symbols': ['BTCUSDT', 'ETHUSDT']
                },
                'Models': {
                    'Breakout Expert': {
                        'ROC-AUC (Val)': self.training_results['breakout_expert']['metrics']['validation']['roc_auc'],
                        'Features': self.training_results['breakout_expert']['feature_count']
                    },
                    'Trend Expert': {
                        'ROC-AUC (Val)': self.training_results['trend_expert']['metrics']['validation']['roc_auc'],
                        'Features': self.training_results['trend_expert']['feature_count']
                    },
                    'Gating System': {
                        'ROC-AUC (Val)': self.training_results['gating_system']['metrics']['validation']['roc_auc'],
                        'Features': self.training_results['gating_system']['feature_count']
                    }
                },
                'Ensemble Performance': {
                    'ROC-AUC (Test)': self.training_results['ensemble_evaluation']['ensemble_metrics']['roc_auc'],
                    'Accuracy (Test)': self.training_results['ensemble_evaluation']['ensemble_metrics']['accuracy'],
                    'F1-Score (Test)': self.training_results['ensemble_evaluation']['ensemble_metrics']['f1_score']
                }
            }
        }
        
        summary_path = self.artifacts_dir / "training_summary.yaml"
        with open(summary_path, 'w', encoding='utf-8') as f:
            yaml.dump(summary, f, default_flow_style=False)
        
        logger.info(f"Resumo executivo salvo em: {summary_path}")
    
    def run_full_training(self) -> None:
        """
        Executa pipeline completo de treinamento.
        """
        start_time = datetime.now()
        
        logger.info("INICIANDO TREINAMENTO APEX-LITE")
        logger.info(f"Timestamp: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Executar todos os passos
            self.step_1_unify_data()
            self.step_2_train_breakout_expert()
            self.step_3_train_trend_expert()
            self.step_4_train_gating_system()
            self.step_5_evaluate_ensemble()
            self.step_6_save_results()
            
            # Calcular duração
            end_time = datetime.now()
            duration = end_time - start_time
            
            logger.info("=" * 60)
            logger.info("TREINAMENTO APEX-LITE CONCLUÍDO COM SUCESSO!")
            logger.info(f"Duração total: {duration}")
            logger.info(f"Modelos salvos em: {self.artifacts_dir}")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"FALHA NO TREINAMENTO: {e}")
            raise

def main():
    """
    Função principal.
    """
    try:
        # Criar trainer
        trainer = APEXLiteTrainer()
        
        # Executar treinamento completo
        trainer.run_full_training()
        
    except Exception as e:
        logger.error(f"Erro fatal: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()