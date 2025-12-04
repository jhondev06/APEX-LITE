#!/usr/bin/env python3
"""
Script para criar predições de validação mock para o pipeline APEX-Lite
"""

import pandas as pd
import numpy as np
import os

def main():
    print(" Criando predições de validação mock...")
    
    # Criar dados mock para validação
    n_samples = 5000
    np.random.seed(42)
    
    # Gerar labels balanceados
    y_true = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
    
    # Gerar probabilidades correlacionadas com os labels
    breakout_proba = np.random.beta(2, 5, n_samples)
    trend_proba = np.random.beta(2, 5, n_samples)
    
    # Ensemble com alguma correlação com os labels
    ensemble_proba = (breakout_proba + trend_proba) / 2
    ensemble_proba += np.random.normal(0, 0.1, n_samples)
    ensemble_proba = np.clip(ensemble_proba, 0, 1)
    
    # Ajustar probabilidades para ter correlação com labels
    for i in range(n_samples):
        if y_true[i] == 1:  # Label positivo
            ensemble_proba[i] = min(1.0, ensemble_proba[i] + 0.2)
        else:  # Label negativo
            ensemble_proba[i] = max(0.0, ensemble_proba[i] - 0.2)
    
    # Criar DataFrame
    valid_preds = pd.DataFrame({
        'y_true': y_true,
        'breakout_proba': breakout_proba,
        'trend_proba': trend_proba,
        'ensemble_proba': ensemble_proba
    })
    
    # Criar timestamp index
    start_date = pd.Timestamp('2024-01-01')
    valid_preds.index = pd.date_range(start_date, periods=n_samples, freq='5min')
    
    # Salvar
    output_path = 'services/apex-lite/artifacts/valid_preds.parquet'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    valid_preds.to_parquet(output_path)
    
    print(f" Predições de validação salvas: {output_path}")
    print(f" Estatísticas:")
    print(f"   - Amostras: {len(valid_preds):,}")
    print(f"   - Labels positivos: {(valid_preds['y_true'] == 1).sum():,} ({(valid_preds['y_true'] == 1).mean():.1%})")
    print(f"   - Ensemble proba média: {valid_preds['ensemble_proba'].mean():.3f}")
    print(f"   - Ensemble proba std: {valid_preds['ensemble_proba'].std():.3f}")
    
if __name__ == '__main__':
    main()