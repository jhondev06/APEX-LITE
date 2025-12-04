#!/usr/bin/env python3
"""
APEX-Lite Metrics Evaluation Module

Este módulo implementa métricas de avaliação avançadas:
- ROC-AUC e curvas ROC
- Brier Score para calibração de probabilidades
- KS Test (Kolmogorov-Smirnov) para separação de classes
- Métricas específicas para trading/finance
- Análise de calibração e confiabilidade

Autor: APEX-Lite Team
Data: 2025-01-15
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Scikit-learn metrics
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    brier_score_loss, log_loss,
    calibration_curve
)

# Scipy para KS test
from scipy import stats
from scipy.stats import ks_2samp

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MetricsEvaluator:
    """
    Classe para avaliação abrangente de modelos de classificação.
    
    Funcionalidades:
    - Métricas básicas de classificação
    - Métricas probabilísticas (Brier Score, Log Loss)
    - Testes estatísticos (KS Test)
    - Análise de calibração
    - Métricas específicas para trading
    - Visualizações e relatórios
    """
    
    def __init__(self, output_dir: str = "results/metrics"):
        """
        Inicializa o avaliador de métricas.
        
        Args:
            output_dir: Diretório para salvar resultados
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Armazenar resultados
        self.results = {}
        
        logger.info(f"MetricsEvaluator inicializado. Output: {self.output_dir}")
    
    def evaluate_classification_metrics(self, y_true: np.ndarray, 
                                       y_pred: np.ndarray,
                                       y_proba: np.ndarray,
                                       model_name: str = "Model") -> Dict[str, float]:
        """
        Calcula métricas básicas de classificação.
        
        Args:
            y_true: Labels verdadeiros
            y_pred: Predições
            y_proba: Probabilidades
            model_name: Nome do modelo
            
        Returns:
            Dicionário com métricas
        """
        logger.info(f"Calculando métricas de classificação para {model_name}...")
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_proba),
            'brier_score': brier_score_loss(y_true, y_proba),
            'log_loss': log_loss(y_true, y_proba)
        }
        
        # Matriz de confusão
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Métricas adicionais
        metrics.update({
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'positive_predictive_value': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'negative_predictive_value': tn / (tn + fn) if (tn + fn) > 0 else 0
        })
        
        # Armazenar resultados
        self.results[f'{model_name}_classification'] = metrics
        
        # Log das métricas principais
        logger.info(f"Métricas {model_name}:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        logger.info(f"  Brier Score: {metrics['brier_score']:.4f}")
        
        return metrics
    
    def calculate_ks_test(self, y_true: np.ndarray, y_proba: np.ndarray,
                         model_name: str = "Model") -> Dict[str, float]:
        """
        Calcula KS Test (Kolmogorov-Smirnov) para separação de classes.
        
        Args:
            y_true: Labels verdadeiros
            y_proba: Probabilidades
            model_name: Nome do modelo
            
        Returns:
            Dicionário com resultados do KS Test
        """
        logger.info(f"Calculando KS Test para {model_name}...")
        
        # Separar probabilidades por classe
        proba_class_0 = y_proba[y_true == 0]
        proba_class_1 = y_proba[y_true == 1]
        
        # Executar KS Test
        ks_statistic, ks_pvalue = ks_2samp(proba_class_0, proba_class_1)
        
        # Calcular KS manual (máxima diferença entre CDFs)
        # Ordenar probabilidades
        sorted_proba = np.sort(y_proba)
        
        # Calcular CDFs empíricas
        cdf_0 = np.searchsorted(np.sort(proba_class_0), sorted_proba, side='right') / len(proba_class_0)
        cdf_1 = np.searchsorted(np.sort(proba_class_1), sorted_proba, side='right') / len(proba_class_1)
        
        # KS statistic manual
        ks_manual = np.max(np.abs(cdf_1 - cdf_0))
        
        ks_results = {
            'ks_statistic': ks_statistic,
            'ks_pvalue': ks_pvalue,
            'ks_manual': ks_manual,
            'ks_significant': ks_pvalue < 0.05,
            'class_0_samples': len(proba_class_0),
            'class_1_samples': len(proba_class_1)
        }
        
        # Armazenar resultados
        self.results[f'{model_name}_ks_test'] = ks_results
        
        logger.info(f"KS Test {model_name}:")
        logger.info(f"  KS Statistic: {ks_statistic:.4f}")
        logger.info(f"  KS P-value: {ks_pvalue:.4f}")
        logger.info(f"  Significativo: {ks_results['ks_significant']}")
        
        return ks_results
    
    def analyze_calibration(self, y_true: np.ndarray, y_proba: np.ndarray,
                           model_name: str = "Model", n_bins: int = 10) -> Dict[str, Any]:
        """
        Analisa calibração das probabilidades.
        
        Args:
            y_true: Labels verdadeiros
            y_proba: Probabilidades
            model_name: Nome do modelo
            n_bins: Número de bins para análise
            
        Returns:
            Dicionário com análise de calibração
        """
        logger.info(f"Analisando calibração para {model_name}...")
        
        # Curva de calibração
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_proba, n_bins=n_bins
        )
        
        # Calcular Brier Score e suas decomposições
        brier_score = brier_score_loss(y_true, y_proba)
        
        # Reliability (confiabilidade)
        reliability = np.sum((fraction_of_positives - mean_predicted_value) ** 2 * 
                           np.histogram(y_proba, bins=n_bins)[0]) / len(y_true)
        
        # Resolution (resolução)
        base_rate = np.mean(y_true)
        resolution = np.sum((fraction_of_positives - base_rate) ** 2 * 
                          np.histogram(y_proba, bins=n_bins)[0]) / len(y_true)
        
        # Uncertainty (incerteza)
        uncertainty = base_rate * (1 - base_rate)
        
        # Brier Score Decomposition: BS = Reliability - Resolution + Uncertainty
        brier_decomp = reliability - resolution + uncertainty
        
        calibration_results = {
            'brier_score': brier_score,
            'brier_decomposition': brier_decomp,
            'reliability': reliability,
            'resolution': resolution,
            'uncertainty': uncertainty,
            'base_rate': base_rate,
            'fraction_of_positives': fraction_of_positives.tolist(),
            'mean_predicted_value': mean_predicted_value.tolist(),
            'n_bins': n_bins
        }
        
        # Armazenar resultados
        self.results[f'{model_name}_calibration'] = calibration_results
        
        logger.info(f"Calibração {model_name}:")
        logger.info(f"  Brier Score: {brier_score:.4f}")
        logger.info(f"  Reliability: {reliability:.4f}")
        logger.info(f"  Resolution: {resolution:.4f}")
        logger.info(f"  Uncertainty: {uncertainty:.4f}")
        
        return calibration_results
    
    def calculate_trading_metrics(self, y_true: np.ndarray, y_proba: np.ndarray,
                                 returns: Optional[np.ndarray] = None,
                                 model_name: str = "Model",
                                 threshold: float = 0.5) -> Dict[str, float]:
        """
        Calcula métricas específicas para trading.
        
        Args:
            y_true: Labels verdadeiros
            y_proba: Probabilidades
            returns: Retornos associados (opcional)
            model_name: Nome do modelo
            threshold: Threshold para decisão
            
        Returns:
            Dicionário com métricas de trading
        """
        logger.info(f"Calculando métricas de trading para {model_name}...")
        
        y_pred = (y_proba > threshold).astype(int)
        
        # Métricas básicas
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Métricas de trading
        trading_metrics = {
            'hit_rate': (tp + tn) / (tp + tn + fp + fn),  # Accuracy
            'precision_long': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'precision_short': tn / (tn + fn) if (tn + fn) > 0 else 0,
            'recall_long': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'recall_short': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'true_positive_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'signal_frequency': (tp + fp) / (tp + tn + fp + fn),
            'signal_accuracy': tp / (tp + fp) if (tp + fp) > 0 else 0
        }
        
        # Se retornos estão disponíveis
        if returns is not None:
            # Retornos por sinal
            long_signals = y_pred == 1
            short_signals = y_pred == 0
            
            if np.sum(long_signals) > 0:
                trading_metrics['avg_return_long'] = np.mean(returns[long_signals])
                trading_metrics['std_return_long'] = np.std(returns[long_signals])
            else:
                trading_metrics['avg_return_long'] = 0
                trading_metrics['std_return_long'] = 0
            
            if np.sum(short_signals) > 0:
                trading_metrics['avg_return_short'] = np.mean(returns[short_signals])
                trading_metrics['std_return_short'] = np.std(returns[short_signals])
            else:
                trading_metrics['avg_return_short'] = 0
                trading_metrics['std_return_short'] = 0
            
            # Sharpe ratio dos sinais
            if trading_metrics['std_return_long'] > 0:
                trading_metrics['sharpe_long'] = trading_metrics['avg_return_long'] / trading_metrics['std_return_long']
            else:
                trading_metrics['sharpe_long'] = 0
            
            if trading_metrics['std_return_short'] > 0:
                trading_metrics['sharpe_short'] = trading_metrics['avg_return_short'] / trading_metrics['std_return_short']
            else:
                trading_metrics['sharpe_short'] = 0
        
        # Armazenar resultados
        self.results[f'{model_name}_trading'] = trading_metrics
        
        logger.info(f"Métricas de Trading {model_name}:")
        logger.info(f"  Hit Rate: {trading_metrics['hit_rate']:.4f}")
        logger.info(f"  Precision Long: {trading_metrics['precision_long']:.4f}")
        logger.info(f"  Signal Frequency: {trading_metrics['signal_frequency']:.4f}")
        
        return trading_metrics
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      model_name: str = "Model", save_plot: bool = True) -> None:
        """
        Plota curva ROC.
        
        Args:
            y_true: Labels verdadeiros
            y_proba: Probabilidades
            model_name: Nome do modelo
            save_plot: Se deve salvar o plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc_score = roc_auc_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = self.output_dir / f'{model_name}_roc_curve.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve salva em: {plot_path}")
        
        plt.show()
    
    def plot_calibration_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                              model_name: str = "Model", n_bins: int = 10,
                              save_plot: bool = True) -> None:
        """
        Plota curva de calibração.
        
        Args:
            y_true: Labels verdadeiros
            y_proba: Probabilidades
            model_name: Nome do modelo
            n_bins: Número de bins
            save_plot: Se deve salvar o plot
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_proba, n_bins=n_bins
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", linewidth=2, 
                label=f'{model_name}')
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.ylabel("Fraction of positives")
        plt.xlabel("Mean predicted probability")
        plt.title(f'Calibration Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = self.output_dir / f'{model_name}_calibration_curve.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Calibration curve salva em: {plot_path}")
        
        plt.show()
    
    def generate_comprehensive_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                    y_proba: np.ndarray, model_name: str = "Model",
                                    returns: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Gera relatório abrangente de métricas.
        
        Args:
            y_true: Labels verdadeiros
            y_pred: Predições
            y_proba: Probabilidades
            model_name: Nome do modelo
            returns: Retornos (opcional)
            
        Returns:
            Dicionário com relatório completo
        """
        logger.info(f"Gerando relatório abrangente para {model_name}...")
        
        # Calcular todas as métricas
        classification_metrics = self.evaluate_classification_metrics(
            y_true, y_pred, y_proba, model_name
        )
        
        ks_results = self.calculate_ks_test(y_true, y_proba, model_name)
        
        calibration_results = self.analyze_calibration(y_true, y_proba, model_name)
        
        trading_metrics = self.calculate_trading_metrics(
            y_true, y_proba, returns, model_name
        )
        
        # Gerar plots
        self.plot_roc_curve(y_true, y_proba, model_name)
        self.plot_calibration_curve(y_true, y_proba, model_name)
        
        # Compilar relatório
        comprehensive_report = {
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'sample_size': len(y_true),
            'class_distribution': {
                'class_0': int(np.sum(y_true == 0)),
                'class_1': int(np.sum(y_true == 1))
            },
            'classification_metrics': classification_metrics,
            'ks_test': ks_results,
            'calibration_analysis': calibration_results,
            'trading_metrics': trading_metrics
        }
        
        # Salvar relatório
        report_path = self.output_dir / f'{model_name}_comprehensive_report.json'
        import json
        with open(report_path, 'w') as f:
            json.dump(comprehensive_report, f, indent=2, default=str)
        
        logger.info(f"Relatório abrangente salvo em: {report_path}")
        
        return comprehensive_report
    
    def compare_models(self, models_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        Compara múltiplos modelos.
        
        Args:
            models_results: Dicionário com resultados de múltiplos modelos
            
        Returns:
            DataFrame com comparação
        """
        comparison_data = []
        
        for model_name, results in models_results.items():
            if 'classification_metrics' in results:
                metrics = results['classification_metrics']
                row = {
                    'Model': model_name,
                    'ROC-AUC': metrics.get('roc_auc', 0),
                    'Accuracy': metrics.get('accuracy', 0),
                    'Precision': metrics.get('precision', 0),
                    'Recall': metrics.get('recall', 0),
                    'F1-Score': metrics.get('f1_score', 0),
                    'Brier Score': metrics.get('brier_score', 0)
                }
                
                # Adicionar KS Test se disponível
                if 'ks_test' in results:
                    row['KS Statistic'] = results['ks_test'].get('ks_statistic', 0)
                
                comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Salvar comparação
        comparison_path = self.output_dir / 'models_comparison.csv'
        comparison_df.to_csv(comparison_path, index=False)
        
        logger.info(f"Comparação de modelos salva em: {comparison_path}")
        
        return comparison_df

def main():
    """
    Função principal para testar métricas.
    """
    try:
        # Criar dados de exemplo
        np.random.seed(42)
        n_samples = 1000
        
        y_true = np.random.randint(0, 2, n_samples)
        y_proba = np.random.beta(2, 2, n_samples)  # Probabilidades mais realistas
        y_pred = (y_proba > 0.5).astype(int)
        
        # Criar avaliador
        evaluator = MetricsEvaluator()
        
        # Gerar relatório abrangente
        report = evaluator.generate_comprehensive_report(
            y_true, y_pred, y_proba, "TestModel"
        )
        
        logger.info(" Teste de métricas concluído")
        
    except Exception as e:
        logger.error(f" Erro no teste: {e}")
        raise

if __name__ == "__main__":
    main()