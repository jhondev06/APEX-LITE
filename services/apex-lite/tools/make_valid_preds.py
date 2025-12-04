#!/usr/bin/env python3
"""
APEX-Lite: Make Validation Predictions

Gera predições de validação usando os modelos treinados para calibração isotônica
e otimização de thresholds por Expected Value.

Usage:
    python tools/make_valid_preds.py --cfg configs/training.yaml --out artifacts/valid_preds.parquet
"""

import argparse
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss
import warnings
warnings.filterwarnings('ignore')

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from apex_lite.purged_kfold import PurgedKFold
from apex_lite.data_unification import load_and_unify_data

def load_config(config_path: str) -> dict:
    """Carrega configuração YAML."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_trained_models(artifacts_dir: str) -> dict:
    """Carrega modelos treinados."""
    models = {}
    
    # Breakout Expert
    breakout_path = os.path.join(artifacts_dir, 'breakout_expert.joblib')
    if os.path.exists(breakout_path):
        models['breakout'] = joblib.load(breakout_path)
        print(f"Breakout Expert carregado: {breakout_path}")
    else:
        raise FileNotFoundError(f"Breakout Expert não encontrado: {breakout_path}")
    
    # Trend Expert
    trend_path = os.path.join(artifacts_dir, 'trend_expert.joblib')
    if os.path.exists(trend_path):
        models['trend'] = joblib.load(trend_path)
        print(f"Trend Expert carregado: {trend_path}")
    else:
        raise FileNotFoundError(f"Trend Expert não encontrado: {trend_path}")
    
    # Gating System
    gating_path = os.path.join(artifacts_dir, 'gating_system.joblib')
    if os.path.exists(gating_path):
        models['gating'] = joblib.load(gating_path)
        print(f"Gating System carregado: {gating_path}")
    else:
        raise FileNotFoundError(f"Gating System não encontrado: {gating_path}")
    
    return models

def generate_validation_predictions(X, y, models, config):
    """Gera predições de validação usando Purged K-Fold."""
    
    # Alinhar features conforme schema esperado
    X = align_features(X, load_expected_feature_names())
    
    # Configurar Purged K-Fold
    cv_config = config['cross_validation']
    n_splits = cv_config['n_splits']
    embargo_minutes = cv_config['embargo']['minutes']
    
    # Assumir que temos timestamps no índice
    if not isinstance(X.index, pd.DatetimeIndex):
        print("Aviso: Índice não é DatetimeIndex, usando índice numérico")
        times = pd.date_range('2021-01-01', periods=len(X), freq='1min')
    else:
        times = X.index
    
    # Criar PurgedKFold
    pkf = PurgedKFold(
        n_splits=n_splits,
        embargo_minutes=embargo_minutes
    )
    
    print(f"\nGerando predições de validação com {n_splits}-fold CV...")
    
    # Predições dos especialistas
    breakout_preds = cross_val_predict(
        models['breakout'], X, y, 
        cv=pkf.split(X, y, times), 
        method='predict_proba'
    )[:, 1]  # Probabilidade da classe positiva
    
    trend_preds = cross_val_predict(
        models['trend'], X, y,
        cv=pkf.split(X, y, times),
        method='predict_proba'
    )[:, 1]
    
    # Criar features para o gating system
    gating_features = pd.DataFrame({
        'breakout_proba': breakout_preds,
        'trend_proba': trend_preds
    })
    
    # Adicionar features de contexto se disponíveis
    context_features = ['volatility_regime', 'market_regime']
    for feat in context_features:
        if feat in X.columns:
            gating_features[feat] = X[feat].values
        else:
            # Criar feature dummy se não existir
            gating_features[feat] = np.random.uniform(0, 1, len(X))
    
    # Predições do gating system
    ensemble_preds = cross_val_predict(
        models['gating'], gating_features, y,
        cv=pkf.split(X, y, times),
        method='predict_proba'
    )[:, 1]
    
    # Criar DataFrame com todas as predições
    valid_preds = pd.DataFrame({
        'timestamp': times,
        'y_true': y,
        'breakout_proba': breakout_preds,
        'trend_proba': trend_preds,
        'ensemble_proba': ensemble_preds
    })
    
    # Calcular métricas de validação
    metrics = {
        'breakout_auc': roc_auc_score(y, breakout_preds),
        'trend_auc': roc_auc_score(y, trend_preds),
        'ensemble_auc': roc_auc_score(y, ensemble_preds),
        'breakout_brier': brier_score_loss(y, breakout_preds),
        'trend_brier': brier_score_loss(y, trend_preds),
        'ensemble_brier': brier_score_loss(y, ensemble_preds)
    }
    
    print("\nMétricas de Validação:")
    print(f"Breakout Expert  - AUC: {metrics['breakout_auc']:.4f}, Brier: {metrics['breakout_brier']:.4f}")
    print(f"Trend Expert     - AUC: {metrics['trend_auc']:.4f}, Brier: {metrics['trend_brier']:.4f}")
    print(f"Ensemble         - AUC: {metrics['ensemble_auc']:.4f}, Brier: {metrics['ensemble_brier']:.4f}")
    
    return valid_preds, metrics

def main():
    parser = argparse.ArgumentParser(description='Gerar predições de validação')
    parser.add_argument('--cfg', required=True, help='Caminho para config de treinamento')
    parser.add_argument('--out', required=True, help='Arquivo de saída (.parquet)')
    parser.add_argument('--artifacts-dir', default='../artifacts', help='Diretório dos artefatos')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Geração de Predições de Validação")
    print("=" * 50)

    # Carregar configuração
    config = load_config(args.cfg)
    print(f"Configuração carregada: {args.cfg}")

    # Carregar modelos treinados
    models = load_trained_models(args.artifacts_dir)

    # Carregar e unificar dados
    print("\nCarregando dataset unificado...")
    X, y = load_and_unify_data(
        data_dir='../../data/processed',
        symbols=['BTCUSDT', 'ETHUSDT'],
        filter_hold=True
    )
    
    print(f"Dataset: {X.shape[0]:,} amostras, {X.shape[1]} features")
    print(f"Target: {y.sum():,} Buy ({y.mean():.1%}), {(~y.astype(bool)).sum():,} Sell ({(1-y.mean()):.1%})")
    
    # Gerar predições de validação
    valid_preds, metrics = generate_validation_predictions(X, y, models, config)
    
    # Salvar predições
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    valid_preds.to_parquet(args.out, index=False)
    print(f"Predições salvas: {args.out}")
    # Salvar métricas
    metrics_file = args.out.replace('.parquet', '_metrics.yaml')
    with open(metrics_file, 'w') as f:
        yaml.dump(metrics, f, default_flow_style=False)

    print(f"Métricas salvas: {metrics_file}")
    print("Predições de validação geradas com sucesso!")

    print(f"Amostras: {len(valid_preds):,}")
    print(f"Ensemble AUC: {metrics['ensemble_auc']:.4f}")
    print(f"Ensemble Brier: {metrics['ensemble_brier']:.4f}")

def load_expected_feature_names() -> list:
    paths = [
        '../../data/processed/BTCUSDT_feature_names.txt',
        '../../data/processed/ETHUSDT_feature_names.txt',
        '../../data/unified/unified_features.parquet'  # fallback: will be ignored unless handled separately
    ]
    for p in paths:
        if os.path.exists(p) and p.endswith('.txt'):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    names = [line.strip() for line in f.readlines() if line.strip()]
                return names
            except Exception:
                continue
    return None


def align_features(X, expected_names: list):
    """Align DataFrame columns to expected_names: add missing as 0.0 and reorder; drop extras."""
    if expected_names is None:
        return X
    # Add missing
    missing = [f for f in expected_names if f not in X.columns]
    for f in missing:
        X[f] = 0.0
    # Reorder and drop extras
    aligned = X.loc[:, [f for f in expected_names if f in X.columns]]
    return aligned

if __name__ == '__main__':
    main()