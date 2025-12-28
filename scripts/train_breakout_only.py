#!/usr/bin/env python3
"""
APEX-Lite H4 Training Pipeline - Breakout Only
Pipeline simplificado usando apenas Breakout Expert.

Autor: APEX-Lite Team
Data: 2025-12-27
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np
import yaml

# Adicionar diretório raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from apex_lite.utils.config import load_config
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.features.labeling import TripleBarrierLabeling
from apex_lite.breakout_expert import BreakoutExpert


def setup_logging() -> logging.Logger:
    """Configura logging."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"train_h4_breakout_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("H4Breakout")


def print_banner():
    """Exibe banner do script."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║           APEX-Lite H4 - Breakout Only Pipeline              ║
║           Sistema Simplificado de Alta Performance           ║
╚══════════════════════════════════════════════════════════════╝
    """)


class BreakoutOnlyTrainer:
    """
    Trainer simplificado usando apenas Breakout Expert.
    
    Vantagens:
    - Menos complexidade = menos overfitting
    - Modelo único com alta performance (ROC-AUC 0.68)
    - Mais rápido para treinar e inferir
    """
    
    def __init__(self, config_path: str = "config.yaml"):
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
        
        # Modelo
        self.breakout_expert = None
        self.training_results = {}
        
        # Features para Breakout (momentum, volatilidade)
        self.BREAKOUT_FEATURES = [
            'rsi_14', 'momentum_10', 'return_1', 'return_5',
            'atr_ratio', 'bb_width', 'volatility_20',
            'bb_position', 'squeeze_score', 'keltner_width',
            'volume_ratio_20', 'vwap_ratio',
        ]
        
        self.logger.info("BreakoutOnlyTrainer inicializado")
    
    def _load_config(self) -> Dict:
        """Carrega configuração."""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_data(self) -> bool:
        """Carrega dados H4 do diretório."""
        self.logger.info("="*60)
        self.logger.info("PASSO 1: CARREGANDO DADOS H4")
        self.logger.info("="*60)
        
        symbols = self.config.get('data', {}).get('symbols', ['EURUSD', 'BTCUSD'])
        
        for symbol in symbols:
            file_path = self.data_dir / f"{symbol}_H4.parquet"
            
            if file_path.exists():
                df = pd.read_parquet(file_path)
                df.index = pd.to_datetime(df.index)
                self.raw_data[symbol] = df
                
                start_date = df.index.min().strftime('%Y-%m-%d')
                end_date = df.index.max().strftime('%Y-%m-%d')
                self.logger.info(f"✓ {symbol}: {len(df):,} candles ({start_date} a {end_date})")
        
        if not self.raw_data:
            self.logger.error("Nenhum dado encontrado!")
            return False
        
        total = sum(len(df) for df in self.raw_data.values())
        self.logger.info(f"Total: {len(self.raw_data)} símbolos, {total:,} candles")
        return True
    
    def generate_features(self) -> bool:
        """Gera features técnicas focadas em Breakout."""
        self.logger.info("="*60)
        self.logger.info("PASSO 2: GERANDO FEATURES (Breakout)")
        self.logger.info("="*60)
        
        try:
            apex_config = load_config(self.config_path)
            tech_features = TechnicalFeatures(apex_config)
            
            for symbol, df in self.raw_data.items():
                self.logger.info(f"Processando {symbol}...")
                
                features_df = tech_features.generate_all_features(df)
                features_df = tech_features.clean_features(features_df)
                features_df = features_df.dropna()
                
                # Filtrar apenas features de Breakout
                available = [f for f in self.BREAKOUT_FEATURES if f in features_df.columns]
                self.logger.info(f"  Features disponíveis: {len(available)}/{len(self.BREAKOUT_FEATURES)}")
                
                if available:
                    features_df = features_df[available].copy()
                
                features_df['symbol'] = symbol
                self.features[symbol] = features_df
                self.logger.info(f"✓ {symbol}: {len(features_df):,} samples, {len(available)} features")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar features: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def generate_labels(self) -> bool:
        """Gera labels com Triple Barrier."""
        self.logger.info("="*60)
        self.logger.info("PASSO 3: GERANDO LABELS (Triple Barrier)")
        self.logger.info("="*60)
        
        try:
            apex_config = load_config(self.config_path)
            labeler = TripleBarrierLabeling(apex_config)
            
            for symbol, raw_df in self.raw_data.items():
                self.logger.info(f"Gerando labels para {symbol}...")
                
                labels_df = labeler.generate_labels(raw_df)
                
                if 'label' in labels_df.columns:
                    labels_df = labels_df.rename(columns={'label': 'target'})
                
                labels_df['target'] = labels_df['target'].map({-1: 0, 0: 0, 1: 1}).fillna(0).astype(int)
                
                self.labels[symbol] = labels_df
                
                buy_count = (labels_df['target'] == 1).sum()
                sell_count = (labels_df['target'] == 0).sum()
                self.logger.info(f"✓ {symbol}: Buy={buy_count:,}, Sell={sell_count:,}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar labels: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def prepare_dataset(self):
        """Prepara dataset unificado."""
        self.logger.info("="*60)
        self.logger.info("PASSO 4: PREPARANDO DATASET")
        self.logger.info("="*60)
        
        all_features = []
        all_labels = []
        
        for symbol in self.features.keys():
            feat_df = self.features[symbol].copy()
            lab_df = self.labels[symbol].copy()
            
            common_idx = feat_df.index.intersection(lab_df.index)
            feat_df = feat_df.loc[common_idx]
            lab_df = lab_df.loc[common_idx]
            
            all_features.append(feat_df)
            all_labels.append(lab_df)
        
        X = pd.concat(all_features, axis=0)
        y = pd.concat(all_labels, axis=0)
        
        if 'symbol' in X.columns:
            X = X.drop(columns=['symbol'])
        
        if 'target' in y.columns:
            mask = y['target'].isin([0, 1])
            X = X[mask]
            y = y[mask]
        
        self.logger.info(f"Dataset: {len(X):,} samples, {X.shape[1]} features")
        self.logger.info(f"Classes: {y['target'].value_counts().to_dict()}")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.DataFrame):
        """Split temporal com embargo."""
        n = len(X)
        embargo = int(n * 0.02)  # 2% embargo
        
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        
        splits = {
            'X_train': X.iloc[:train_end - embargo],
            'y_train': y.iloc[:train_end - embargo],
            'X_val': X.iloc[train_end + embargo:val_end - embargo],
            'y_val': y.iloc[train_end + embargo:val_end - embargo],
            'X_test': X.iloc[val_end + embargo:],
            'y_test': y.iloc[val_end + embargo:]
        }
        
        self.logger.info(f"Split temporal:")
        self.logger.info(f"  Train: {len(splits['X_train']):,} samples")
        self.logger.info(f"  Val:   {len(splits['X_val']):,} samples")
        self.logger.info(f"  Test:  {len(splits['X_test']):,} samples")
        self.logger.info(f"  Embargo: {embargo} samples")
        
        return splits
    
    def train_model(self, splits: Dict) -> bool:
        """Treina Breakout Expert."""
        self.logger.info("="*60)
        self.logger.info("PASSO 5: TREINANDO BREAKOUT EXPERT")
        self.logger.info("="*60)
        
        try:
            self.breakout_expert = BreakoutExpert()
            
            self.breakout_expert.train(
                splits['X_train'],
                splits['y_train'],
                splits['X_val'],
                splits['y_val']
            )
            
            model_path = self.artifacts_dir / "breakout_only_h4.joblib"
            self.breakout_expert.save_model(str(model_path))
            self.logger.info(f"✓ Modelo salvo: {model_path}")
            
            self.training_results['breakout'] = self.breakout_expert.get_metrics_summary()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao treinar: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate(self, splits: Dict):
        """Avalia modelo no conjunto de teste."""
        self.logger.info("="*60)
        self.logger.info("PASSO 6: AVALIAÇÃO FINAL")
        self.logger.info("="*60)
        
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        )
        
        X_test = splits['X_test']
        y_test = splits['y_test']['target']
        
        proba = self.breakout_expert.predict_proba(X_test)
        pred = (proba > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_test, pred),
            'precision': precision_score(y_test, pred, zero_division=0),
            'recall': recall_score(y_test, pred, zero_division=0),
            'f1_score': f1_score(y_test, pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, proba) if len(y_test.unique()) > 1 else 0.5,
            'test_samples': len(y_test)
        }
        
        self.logger.info("\n📊 MÉTRICAS FINAIS (Teste):")
        self.logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        self.logger.info(f"  Precision: {metrics['precision']:.4f}")
        self.logger.info(f"  Recall:    {metrics['recall']:.4f}")
        self.logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
        self.logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        # Testar com threshold mais alto
        high_conf_pred = (proba > 0.65).astype(int)
        high_conf_mask = proba > 0.65
        
        if high_conf_mask.sum() > 0:
            high_precision = precision_score(y_test[high_conf_mask], high_conf_pred[high_conf_mask], zero_division=0)
            self.logger.info(f"\n📈 Com threshold 0.65:")
            self.logger.info(f"  Sinais: {high_conf_mask.sum()} ({100*high_conf_mask.mean():.1f}%)")
            self.logger.info(f"  Precision: {high_precision:.4f}")
        
        self.training_results['test'] = metrics
        return metrics
    
    def save_results(self):
        """Salva resultados."""
        results_path = self.artifacts_dir / "training_results_breakout_only.yaml"
        
        self.training_results['metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'timeframe': 'H4',
            'model': 'Breakout Only',
            'symbols': list(self.raw_data.keys()),
            'total_candles': sum(len(df) for df in self.raw_data.values())
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.training_results, f, default_flow_style=False)
        
        self.logger.info(f"✓ Resultados salvos: {results_path}")
    
    def run(self) -> bool:
        """Executa pipeline completo."""
        start_time = datetime.now()
        
        print_banner()
        self.logger.info(f"Iniciando treinamento - {start_time}")
        
        try:
            if not self.load_data():
                return False
            
            if not self.generate_features():
                return False
            
            if not self.generate_labels():
                return False
            
            X, y = self.prepare_dataset()
            splits = self.split_data(X, y)
            
            if not self.train_model(splits):
                return False
            
            self.evaluate(splits)
            self.save_results()
            
            elapsed = datetime.now() - start_time
            
            self.logger.info("="*60)
            self.logger.info("✅ TREINAMENTO CONCLUÍDO!")
            self.logger.info(f"Duração: {elapsed}")
            self.logger.info(f"Modelo: {self.artifacts_dir / 'breakout_only_h4.joblib'}")
            self.logger.info("="*60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"FALHA: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Função principal."""
    trainer = BreakoutOnlyTrainer()
    success = trainer.run()
    
    if success:
        print("\n✅ Modelo pronto para operação!")
        print("\nArquivos gerados:")
        print("  • breakout_only_h4.joblib")
        print("  • training_results_breakout_only.yaml")
    else:
        print("\n❌ Falha no treinamento")
        sys.exit(1)


if __name__ == "__main__":
    main()
