#!/usr/bin/env python3
"""
APEX-Lite MT5 H4 Training Pipeline

Script para treinamento dos modelos usando dados H4 do MT5:
- Carrega dados EURUSD e BTCUSD em H4
- Gera features técnicas
- Cria labels com Triple Barrier
- Treina Breakout Expert, Trend Expert, e Gating System
- Salva modelos prontos para operação

Uso:
    python scripts/train_mt5_h4.py

Autor: APEX-Lite Team
Data: 2025-12-24
"""

import sys
import os
from pathlib import Path
import logging
from datetime import datetime
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any
import yaml
import joblib

# Adicionar diretório raiz ao path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Imports do APEX-Lite
from apex_lite.utils.config import load_config, Config
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.breakout_expert import BreakoutExpert
from apex_lite.trend_expert import TrendExpert
from apex_lite.gating_system import GatingSystem


def setup_logging():
    """Configura logging para o script."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"training_h4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("MT5H4Training")


def print_banner():
    """Exibe banner do script."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║               APEX-Lite H4 Training Pipeline                 ║
║               Treinamento de Modelos para H4                 ║
╚══════════════════════════════════════════════════════════════╝
    """)


class H4ModelTrainer:
    """
    Trainer especializado para modelos H4.
    
    Adapta o pipeline APEX-Lite para timeframe H4:
    - Labeling com horizonte de 24h (6 candles H4)
    - Features técnicas adaptadas
    - Risk params ajustados
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Inicializa o trainer.
        
        Args:
            config_path: Caminho para arquivo de configuração
        """
        self.logger = setup_logging()
        self.config_path = config_path
        self.config = self._load_config()
        
        # Diretórios
        self.data_dir = Path("data/mt5")
        self.artifacts_dir = Path("artifacts")
        self.artifacts_dir.mkdir(exist_ok=True)
        
        # Dados
        self.raw_data: Dict[str, pd.DataFrame] = {}
        self.features: Dict[str, pd.DataFrame] = {}
        self.labels: Dict[str, pd.DataFrame] = {}
        
        # Modelos
        self.breakout_expert = None
        self.trend_expert = None
        self.gating_system = None
        
        # Resultados
        self.training_results = {}
        
        self.logger.info("H4ModelTrainer inicializado")
    
    def _load_config(self) -> Dict[str, Any]:
        """Carrega configuração."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            self.logger.error(f"Erro ao carregar config: {e}")
            return {}
    
    def load_data(self) -> bool:
        """
        Carrega dados H4 do MT5.
        
        Returns:
            True se carregou com sucesso
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 1: CARREGANDO DADOS H4")
        self.logger.info("="*60)
        
        try:
            for parquet_file in self.data_dir.glob("*.parquet"):
                symbol = parquet_file.stem.replace("_H4", "")
                
                df = pd.read_parquet(parquet_file)
                
                # Garantir que o índice é datetime
                if not isinstance(df.index, pd.DatetimeIndex):
                    if 'timestamp' in df.columns:
                        df = df.set_index('timestamp')
                    df.index = pd.to_datetime(df.index)
                
                self.raw_data[symbol] = df
                self.logger.info(f"✓ {symbol}: {len(df):,} candles ({df.index.min().date()} a {df.index.max().date()})")
            
            if not self.raw_data:
                self.logger.error("Nenhum dado encontrado em data/mt5/")
                return False
            
            total_candles = sum(len(df) for df in self.raw_data.values())
            self.logger.info(f"Total: {len(self.raw_data)} símbolos, {total_candles:,} candles")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao carregar dados: {e}")
            return False
    
    def generate_features(self) -> bool:
        """
        Gera features técnicas para cada símbolo.
        
        Returns:
            True se gerou com sucesso
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 2: GERANDO FEATURES TÉCNICAS")
        self.logger.info("="*60)
        
        # Features BREAKOUT: momentum, volatilidade, squeeze
        self.BREAKOUT_FEATURES = [
            'rsi_14', 'momentum_10', 'return_1', 'return_5',
            'atr_ratio', 'bb_width', 'volatility_20',
            'bb_position', 'squeeze_score', 'keltner_width',
            'volume_ratio_20', 'vwap_ratio',
        ]
        
        # Features TREND: médias móveis, MACD, ADX, direção
        self.TREND_FEATURES = [
            'sma_20_ratio', 'sma_50_ratio', 'ema_12_ratio', 'ema_26_ratio',
            'macd', 'macd_signal', 'macd_hist',
            'adx', 'plus_di', 'minus_di',
            'trend_direction', 'trend_strength',
            'price_vs_sma_200', 'ema_cross',
        ]
        
        # Todas as features que queremos manter
        ALL_USEFUL_FEATURES = list(set(self.BREAKOUT_FEATURES + self.TREND_FEATURES))
        
        try:
            # Inicializar gerador de features com Config do projeto
            apex_config = load_config(self.config_path)
            tech_features = TechnicalFeatures(apex_config)
            
            for symbol, df in self.raw_data.items():
                self.logger.info(f"Processando {symbol}...")
                
                # Gerar TODAS as features
                features_df = tech_features.generate_all_features(df)
                
                # Limpar features
                features_df = tech_features.clean_features(features_df)
                
                # Remover NaN do início (devido a lookback das médias móveis)
                features_df = features_df.dropna()
                
                # Manter todas as features úteis disponíveis
                available_features = [f for f in features_df.columns if f != 'symbol']
                
                # Log de features disponíveis por categoria
                breakout_available = [f for f in self.BREAKOUT_FEATURES if f in features_df.columns]
                trend_available = [f for f in self.TREND_FEATURES if f in features_df.columns]
                
                self.logger.info(f"  Breakout features: {len(breakout_available)}/{len(self.BREAKOUT_FEATURES)}")
                self.logger.info(f"  Trend features: {len(trend_available)}/{len(self.TREND_FEATURES)}")
                
                # Adicionar coluna de símbolo
                features_df['symbol'] = symbol
                
                self.features[symbol] = features_df
                self.logger.info(f"✓ {symbol}: {len(features_df):,} samples, {len(available_features)} features")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar features: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def generate_labels(self) -> bool:
        """
        Gera labels com Triple Barrier para H4.
        
        Configuração adaptada para H4:
        - Horizonte: 6 candles (24h)
        - ATR para profit/stop: 14 períodos
        
        Returns:
            True se gerou com sucesso
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 3: GERANDO LABELS (Triple Barrier)")
        self.logger.info("="*60)
        
        try:
            # Carregar config
            apex_config = load_config(self.config_path)
            
            for symbol, df in self.raw_data.items():
                self.logger.info(f"Gerando labels para {symbol}...")
                
                # Usar TripleBarrierLabeling com config
                labeling = TripleBarrierLabeling(apex_config)
                
                # Gerar labels
                labels_df = labeling.generate_labels(df)
                
                if labels_df.empty:
                    self.logger.warning(f"Nenhum label gerado para {symbol}")
                    continue
                
                # Alinhar com features
                if symbol in self.features:
                    common_index = self.features[symbol].index.intersection(labels_df.index)
                    
                    if len(common_index) == 0:
                        self.logger.warning(f"Sem interseção de índices para {symbol}")
                        continue
                    
                    # Criar DataFrame de target a partir dos labels
                    target_df = pd.DataFrame({
                        'target': labels_df.loc[common_index, 'label'].map({-1: 0, 0: 0, 1: 1})  # Mapear para 0/1
                    })
                    
                    self.labels[symbol] = target_df
                    self.features[symbol] = self.features[symbol].loc[common_index]
                    
                    # Estatísticas
                    label_counts = target_df['target'].value_counts()
                    self.logger.info(f"✓ {symbol}: {len(target_df):,} labels")
                    self.logger.info(f"  Distribuição: {label_counts.to_dict()}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar labels: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def prepare_unified_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepara dataset unificado para treinamento.
        
        Returns:
            Tuple (X, y) com features e labels
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 4: PREPARANDO DATASET UNIFICADO")
        self.logger.info("="*60)
        
        # Concatenar todos os símbolos
        all_features = []
        all_labels = []
        
        for symbol in self.features.keys():
            all_features.append(self.features[symbol])
            all_labels.append(self.labels[symbol])
        
        X = pd.concat(all_features, axis=0)
        y = pd.concat(all_labels, axis=0)
        
        # Remover coluna symbol das features (não é feature numérica)
        if 'symbol' in X.columns:
            X = X.drop(columns=['symbol'])
        
        # Filtrar apenas labels Buy (1) e Sell (0), remover Hold
        if 'target' in y.columns:
            mask = y['target'].isin([0, 1])
            X = X[mask]
            y = y[mask]
        
        self.logger.info(f"Dataset unificado: {len(X):,} samples, {X.shape[1]} features")
        self.logger.info(f"Distribuição de classes: {y['target'].value_counts().to_dict()}")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.DataFrame, 
                   test_size: float = 0.2, val_size: float = 0.2) -> Dict:
        """
        Divide dados em train/val/test de forma temporal.
        
        Args:
            X: Features
            y: Labels
            test_size: Proporção de teste
            val_size: Proporção de validação
            
        Returns:
            Dicionário com splits
        """
        n = len(X)
        
        # Split temporal (não aleatório!)
        test_start = int(n * (1 - test_size))
        val_start = int(test_start * (1 - val_size))
        
        splits = {
            'X_train': X.iloc[:val_start],
            'y_train': y.iloc[:val_start],
            'X_val': X.iloc[val_start:test_start],
            'y_val': y.iloc[val_start:test_start],
            'X_test': X.iloc[test_start:],
            'y_test': y.iloc[test_start:]
        }
        
        self.logger.info(f"Split temporal:")
        self.logger.info(f"  Train: {len(splits['X_train']):,} samples")
        self.logger.info(f"  Val:   {len(splits['X_val']):,} samples")
        self.logger.info(f"  Test:  {len(splits['X_test']):,} samples")
        
        return splits
    
    def walk_forward_validation(self, X: pd.DataFrame, y: pd.DataFrame, 
                                n_splits: int = 5, test_ratio: float = 0.2) -> Dict:
        """
        Walk-Forward Validation - Validação temporal mais robusta.
        
        Divide os dados em múltiplas janelas temporais onde:
        - Cada split treina no passado e valida no futuro
        - Simula como o modelo performaria em produção
        
        Args:
            X: Features
            y: Labels
            n_splits: Número de splits walk-forward
            test_ratio: Proporção de cada split para teste
            
        Returns:
            Dicionário com resultados agregados de todos os splits
        """
        self.logger.info("="*60)
        self.logger.info("WALK-FORWARD VALIDATION")
        self.logger.info("="*60)
        
        n = len(X)
        split_size = n // n_splits
        
        all_results = []
        
        for i in range(n_splits - 1):  # Último split é reservado para teste final
            # Janela de treino: do início até o final deste split
            train_end = (i + 1) * split_size
            
            # Janela de validação: próximo split
            val_start = train_end
            val_end = min((i + 2) * split_size, n)
            
            # Embargo: pular algumas amostras para evitar leakage
            embargo_samples = int(split_size * 0.1)  # 10% de embargo
            train_end_with_embargo = train_end - embargo_samples
            val_start_with_embargo = val_start + embargo_samples
            
            if train_end_with_embargo < split_size * 0.5:  # Mínimo de dados
                continue
            
            X_train = X.iloc[:train_end_with_embargo]
            y_train = y.iloc[:train_end_with_embargo]
            X_val = X.iloc[val_start_with_embargo:val_end]
            y_val = y.iloc[val_start_with_embargo:val_end]
            
            self.logger.info(f"\n--- Walk-Forward Split {i+1}/{n_splits-1} ---")
            self.logger.info(f"  Train: {len(X_train):,} samples (até índice {train_end_with_embargo})")
            self.logger.info(f"  Val:   {len(X_val):,} samples (índice {val_start_with_embargo} a {val_end})")
            
            all_results.append({
                'split': i + 1,
                'train_size': len(X_train),
                'val_size': len(X_val),
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val,
                'y_val': y_val
            })
        
        # Último split para teste final (out-of-sample)
        final_train_end = int(n * 0.8)
        embargo_samples = int(n * 0.02)
        
        final_splits = {
            'X_train': X.iloc[:final_train_end - embargo_samples],
            'y_train': y.iloc[:final_train_end - embargo_samples],
            'X_val': X.iloc[final_train_end - embargo_samples:final_train_end],
            'y_val': y.iloc[final_train_end - embargo_samples:final_train_end],
            'X_test': X.iloc[final_train_end + embargo_samples:],
            'y_test': y.iloc[final_train_end + embargo_samples:],
            'walk_forward_splits': all_results
        }
        
        self.logger.info(f"\n--- Split Final (Out-of-Sample) ---")
        self.logger.info(f"  Train: {len(final_splits['X_train']):,} samples")
        self.logger.info(f"  Val:   {len(final_splits['X_val']):,} samples")
        self.logger.info(f"  Test:  {len(final_splits['X_test']):,} samples")
        self.logger.info(f"  Walk-Forward splits: {len(all_results)}")
        
        return final_splits
    
    def train_experts(self, splits: Dict) -> bool:
        """
        Treina Breakout Expert e Trend Expert com features específicas.
        
        Args:
            splits: Dicionário com splits de dados
            
        Returns:
            True se treinou com sucesso
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 5: TREINANDO ESPECIALISTAS")
        self.logger.info("="*60)
        
        try:
            # ======== PREPARAR FEATURES ESPECÍFICAS ========
            all_columns = splits['X_train'].columns.tolist()
            
            # Features para Breakout (momentum, volatilidade)
            breakout_cols = [c for c in self.BREAKOUT_FEATURES if c in all_columns]
            if not breakout_cols:
                breakout_cols = all_columns  # Fallback
            self.logger.info(f"Breakout usando {len(breakout_cols)} features: {breakout_cols[:5]}...")
            
            # Features para Trend (EMAs, MACD, ADX)  
            trend_cols = [c for c in self.TREND_FEATURES if c in all_columns]
            if not trend_cols:
                trend_cols = all_columns  # Fallback
            self.logger.info(f"Trend usando {len(trend_cols)} features: {trend_cols[:5]}...")
            
            # ======== Breakout Expert ========
            self.logger.info("\n--- Breakout Expert ---")
            self.breakout_expert = BreakoutExpert()
            
            self.breakout_expert.train(
                splits['X_train'][breakout_cols],
                splits['y_train'],
                splits['X_val'][breakout_cols],
                splits['y_val']
            )
            
            breakout_path = self.artifacts_dir / "breakout_expert_h4.joblib"
            self.breakout_expert.save_model(str(breakout_path))
            self.logger.info(f"✓ Breakout Expert salvo: {breakout_path}")
            
            self.training_results['breakout'] = self.breakout_expert.get_metrics_summary()
            
            # Guardar colunas usadas
            self.breakout_columns = breakout_cols
            
            # ======== Trend Expert ========
            self.logger.info("\n--- Trend Expert ---")
            self.trend_expert = TrendExpert()
            
            self.trend_expert.train(
                splits['X_train'][trend_cols],
                splits['y_train'],
                splits['X_val'][trend_cols],
                splits['y_val']
            )
            
            trend_path = self.artifacts_dir / "trend_expert_h4.joblib"
            self.trend_expert.save_model(str(trend_path))
            self.logger.info(f"✓ Trend Expert salvo: {trend_path}")
            
            self.training_results['trend'] = self.trend_expert.get_metrics_summary()
            
            # Guardar colunas usadas
            self.trend_columns = trend_cols
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao treinar especialistas: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def train_gating(self, splits: Dict) -> bool:
        """
        Treina sistema de gating.
        
        Args:
            splits: Dicionário com splits de dados
            
        Returns:
            True se treinou com sucesso
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 6: TREINANDO GATING SYSTEM")
        self.logger.info("="*60)
        
        try:
            # Obter probabilidades dos especialistas (usando features específicas)
            breakout_proba_train = self.breakout_expert.predict_proba(
                splits['X_train'][self.breakout_columns], use_calibrated=False
            )
            trend_proba_train = self.trend_expert.predict_proba(
                splits['X_train'][self.trend_columns], use_calibrated=False
            )
            
            breakout_proba_val = self.breakout_expert.predict_proba(
                splits['X_val'][self.breakout_columns], use_calibrated=False
            )
            trend_proba_val = self.trend_expert.predict_proba(
                splits['X_val'][self.trend_columns], use_calibrated=False
            )
            
            # Treinar gating
            self.gating_system = GatingSystem()
            
            self.gating_system.train(
                splits['X_train'],
                breakout_proba_train, trend_proba_train,
                breakout_proba_val, trend_proba_val,
                splits['y_train'], splits['y_val'],
                splits['X_val']
            )
            
            gating_path = self.artifacts_dir / "gating_system_h4.joblib"
            self.gating_system.save_model(str(gating_path))
            self.logger.info(f"✓ Gating System salvo: {gating_path}")
            
            self.training_results['gating'] = self.gating_system.get_metrics_summary()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao treinar gating: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate_ensemble(self, splits: Dict) -> Dict[str, Any]:
        """
        Avalia performance do ensemble no conjunto de teste.
        
        Args:
            splits: Dicionário com splits de dados
            
        Returns:
            Métricas de avaliação
        """
        self.logger.info("="*60)
        self.logger.info("PASSO 7: AVALIAÇÃO DO ENSEMBLE")
        self.logger.info("="*60)
        
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, classification_report
        )
        
        X_test = splits['X_test']
        y_test = splits['y_test']['target']
        
        # Probabilidades dos especialistas (usando features específicas)
        breakout_proba = self.breakout_expert.predict_proba(X_test[self.breakout_columns])
        trend_proba = self.trend_expert.predict_proba(X_test[self.trend_columns])
        
        # Probabilidade final do ensemble
        final_proba = self.gating_system.predict_proba(X_test, breakout_proba, trend_proba)
        final_pred = (final_proba > 0.5).astype(int)
        
        # Calcular métricas
        metrics = {
            'accuracy': accuracy_score(y_test, final_pred),
            'precision': precision_score(y_test, final_pred, zero_division=0),
            'recall': recall_score(y_test, final_pred, zero_division=0),
            'f1_score': f1_score(y_test, final_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, final_proba) if len(y_test.unique()) > 1 else 0.5,
            'test_samples': len(y_test)
        }
        
        self.logger.info("\n📊 MÉTRICAS DO ENSEMBLE (Teste):")
        self.logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        self.logger.info(f"  Precision: {metrics['precision']:.4f}")
        self.logger.info(f"  Recall:    {metrics['recall']:.4f}")
        self.logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
        self.logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        self.training_results['ensemble'] = metrics
        
        return metrics
    
    def save_training_results(self):
        """Salva resultados do treinamento."""
        results_path = self.artifacts_dir / "training_results_h4.yaml"
        
        self.training_results['metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'timeframe': 'H4',
            'symbols': list(self.raw_data.keys()),
            'total_candles': sum(len(df) for df in self.raw_data.values())
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.training_results, f, default_flow_style=False)
        
        self.logger.info(f"✓ Resultados salvos: {results_path}")
    
    def run_full_pipeline(self) -> bool:
        """
        Executa pipeline completo de treinamento com Walk-Forward Validation.
        
        Returns:
            True se treinou com sucesso
        """
        start_time = datetime.now()
        
        print_banner()
        self.logger.info(f"Iniciando treinamento H4 - {start_time}")
        
        try:
            # 1. Carregar dados
            if not self.load_data():
                return False
            
            # 2. Gerar features
            if not self.generate_features():
                return False
            
            # 3. Gerar labels
            if not self.generate_labels():
                return False
            
            # 4. Preparar dataset unificado
            X, y = self.prepare_unified_dataset()
            
            # 5. Walk-Forward Validation (mais robusto que split simples)
            splits = self.walk_forward_validation(X, y, n_splits=5)
            
            # 6. Treinar especialistas
            if not self.train_experts(splits):
                return False
            
            # 7. Treinar gating
            if not self.train_gating(splits):
                return False
            
            # 8. Avaliar ensemble
            self.evaluate_ensemble(splits)
            
            # 9. Avaliar em Walk-Forward splits (validação extra)
            self.evaluate_walk_forward(splits)
            
            # 10. Salvar resultados
            self.save_training_results()
            
            # Finalizar
            elapsed = datetime.now() - start_time
            
            self.logger.info("="*60)
            self.logger.info("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
            self.logger.info(f"Duração: {elapsed}")
            self.logger.info(f"Modelos salvos em: {self.artifacts_dir}")
            self.logger.info("="*60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"FALHA NO TREINAMENTO: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate_walk_forward(self, splits: Dict):
        """
        Avalia modelos em cada split do Walk-Forward para validação extra.
        
        Args:
            splits: Dicionário com splits incluindo walk_forward_splits
        """
        if 'walk_forward_splits' not in splits:
            self.logger.info("Walk-Forward splits não disponíveis, pulando avaliação extra")
            return
        
        self.logger.info("="*60)
        self.logger.info("AVALIAÇÃO WALK-FORWARD (Validação Extra)")
        self.logger.info("="*60)
        
        from sklearn.metrics import roc_auc_score, accuracy_score
        
        wf_results = []
        
        for wf_split in splits['walk_forward_splits']:
            split_num = wf_split['split']
            X_val = wf_split['X_val']
            y_val = wf_split['y_val']['target']
            
            try:
                # Obter probabilidades dos modelos treinados (features específicas)
                breakout_proba = self.breakout_expert.predict_proba(X_val[self.breakout_columns])
                trend_proba = self.trend_expert.predict_proba(X_val[self.trend_columns])
                final_proba = self.gating_system.predict_proba(X_val, breakout_proba, trend_proba)
                final_pred = (final_proba > 0.5).astype(int)
                
                # Calcular métricas
                if len(y_val.unique()) > 1:
                    roc_auc = roc_auc_score(y_val, final_proba)
                else:
                    roc_auc = 0.5
                
                accuracy = accuracy_score(y_val, final_pred)
                
                wf_results.append({
                    'split': split_num,
                    'roc_auc': roc_auc,
                    'accuracy': accuracy,
                    'samples': len(y_val)
                })
                
                self.logger.info(f"  Split {split_num}: ROC-AUC={roc_auc:.4f}, Acc={accuracy:.4f}, n={len(y_val)}")
                
            except Exception as e:
                self.logger.warning(f"  Split {split_num}: Erro - {e}")
        
        if wf_results:
            avg_roc = sum(r['roc_auc'] for r in wf_results) / len(wf_results)
            avg_acc = sum(r['accuracy'] for r in wf_results) / len(wf_results)
            
            self.logger.info(f"\n📊 MÉDIA WALK-FORWARD:")
            self.logger.info(f"  ROC-AUC médio: {avg_roc:.4f}")
            self.logger.info(f"  Accuracy média: {avg_acc:.4f}")
            
            self.training_results['walk_forward'] = {
                'splits': wf_results,
                'avg_roc_auc': avg_roc,
                'avg_accuracy': avg_acc
            }


def main():
    """Função principal."""
    trainer = H4ModelTrainer()
    
    success = trainer.run_full_pipeline()
    
    if success:
        print("\n✅ Modelos prontos para operação!")
        print("\nArquivos gerados:")
        for f in Path("artifacts").glob("*_h4.*"):
            print(f"  • {f.name}")
    else:
        print("\n❌ Treinamento falhou. Verifique logs/")
        sys.exit(1)


if __name__ == "__main__":
    main()
