#!/usr/bin/env python3
"""
Script simples para gerar predições de validação
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent))
from apex_lite.data_unification import load_and_unify_data

def main():
    print("Gerando predições de validação...")
    
    # Carregar dados unificados
    print("Carregando dados...")
    X, y = load_and_unify_data(
        data_dir='../../data/processed',
        symbols=['BTCUSDT', 'ETHUSDT'],
        filter_hold=True
    )
    
    print(f"Dados carregados: {len(X):,} amostras, {X.shape[1]} features")
    
    # Alinhamento de features conforme schema usado no treinamento
    X = align_features_df(X, load_expected_feature_names())
    
    # Split para validação (usar 30% para validação)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Conjunto de validação: {len(X_val):,} amostras")
    
    # Carregar modelos
    print("Carregando modelos...")
    breakout_expert = joblib.load('artifacts/breakout_expert.joblib')
    trend_expert = joblib.load('artifacts/trend_expert.joblib')
    gating_system = joblib.load('artifacts/gating_system.joblib')
    
    # Gerar predições dos especialistas
    print("Gerando predições dos especialistas...")
    breakout_proba = breakout_expert.predict_proba(X_val)[:, 1]
    trend_proba = trend_expert.predict_proba(X_val)[:, 1]
    
    # Features para gating
    gating_features = pd.DataFrame({
        'breakout_proba': breakout_proba,
        'trend_proba': trend_proba
    })
    
    # Adicionar features de contexto se disponíveis
    context_features = ['volatility_regime', 'market_regime']
    for feat in context_features:
        if feat in X_val.columns:
            gating_features[feat] = X_val[feat].values
        else:
            gating_features[feat] = 0.5  # Valor neutro
    
    # Predição do ensemble
    print("Gerando predições do ensemble...")
    ensemble_proba = gating_system.predict_proba(gating_features)[:, 1]
    
    # Criar DataFrame de predições
    valid_preds = pd.DataFrame({
        'y_true': y_val.values,
        'breakout_proba': breakout_proba,
        'trend_proba': trend_proba,
        'ensemble_proba': ensemble_proba
    }, index=X_val.index)
    
    # Salvar predições
    output_path = 'artifacts/valid_preds.parquet'
    os.makedirs('artifacts', exist_ok=True)
    valid_preds.to_parquet(output_path)
    
    print(f"Predições de validação salvas: {output_path}")
    print("Estatísticas:")
    print(f"   - Amostras: {len(valid_preds):,}")
    print(f"   - Labels positivos: {(valid_preds['y_true'] == 1).sum():,} ({(valid_preds['y_true'] == 1).mean():.1%})")
    print(f"   - Ensemble proba média: {valid_preds['ensemble_proba'].mean():.3f}")
    print(f"   - Ensemble proba std: {valid_preds['ensemble_proba'].std():.3f}")
    
def load_expected_feature_names() -> list:
    paths = [
        '../../data/processed/BTCUSDT_feature_names.txt',
        '../../data/processed/ETHUSDT_feature_names.txt'
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    names = [line.strip() for line in f.readlines() if line.strip()]
                return names
            except Exception:
                continue
    return None


def align_features_df(X, expected_names: list):
    if expected_names is None:
        return X
    missing = [f for f in expected_names if f not in X.columns]
    for f in missing:
        X[f] = 0.0
    return X.loc[:, [f for f in expected_names if f in X.columns]]


if __name__ == '__main__':
    main()