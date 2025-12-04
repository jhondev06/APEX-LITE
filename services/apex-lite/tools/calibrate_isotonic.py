#!/usr/bin/env python3
"""
APEX-Lite: Calibração Isotônica

Realiza calibração isotônica das probabilidades dos modelos para garantir
que as probabilidades preditas sejam bem calibradas.

Critérios GO/NO-GO:
- KS p-value ≥ 0.05 (probabilidades bem calibradas)
- Brier Score ≤ 0.20 (boa qualidade probabilística)

Usage:
    python tools/calibrate_isotonic.py \
        --in artifacts/valid_preds.parquet \
        --out models/apex_isotonic.joblib \
        --min-ks 0.05 \
        --plot artifacts/calibration_plot.png
"""

import argparse
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configurar matplotlib para não usar GUI
plt.switch_backend('Agg')
sns.set_style('whitegrid')

def load_validation_predictions(file_path: str) -> pd.DataFrame:
    """Carrega predições de validação."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    
    df = pd.read_parquet(file_path)
    print(f" Predições carregadas: {len(df):,} amostras")
    
    required_cols = ['y_true', 'ensemble_proba']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing_cols}")
    
    return df

def kolmogorov_smirnov_test(y_true, y_prob, n_bins=10):
    """Realiza teste Kolmogorov-Smirnov para calibração."""
    
    # Criar bins de probabilidade
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    observed_freqs = []
    expected_freqs = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Encontrar predições neste bin
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        
        if in_bin.sum() > 0:
            # Frequência observada (proporção real de positivos)
            observed_freq = y_true[in_bin].mean()
            
            # Frequência esperada (média das probabilidades preditas)
            expected_freq = y_prob[in_bin].mean()
            
            observed_freqs.append(observed_freq)
            expected_freqs.append(expected_freq)
    
    if len(observed_freqs) < 2:
        return 0.0, 1.0  # Não há dados suficientes
    
    # Teste KS
    ks_stat, p_value = stats.ks_2samp(observed_freqs, expected_freqs)
    
    return ks_stat, p_value

def fit_isotonic_calibration(y_true, y_prob):
    """Ajusta calibração isotônica."""
    
    # Criar calibrador isotônico
    calibrator = IsotonicRegression(out_of_bounds='clip')
    
    # Ajustar calibrador
    calibrator.fit(y_prob, y_true)
    
    # Aplicar calibração
    y_prob_calibrated = calibrator.predict(y_prob)
    
    return calibrator, y_prob_calibrated

def evaluate_calibration(y_true, y_prob_raw, y_prob_calibrated):
    """Avalia qualidade da calibração."""
    
    metrics = {}
    
    # Brier Score (antes e depois)
    metrics['brier_raw'] = brier_score_loss(y_true, y_prob_raw)
    metrics['brier_calibrated'] = brier_score_loss(y_true, y_prob_calibrated)
    metrics['brier_improvement'] = metrics['brier_raw'] - metrics['brier_calibrated']
    
    # Teste KS (antes e depois)
    ks_raw, p_raw = kolmogorov_smirnov_test(y_true, y_prob_raw)
    ks_cal, p_cal = kolmogorov_smirnov_test(y_true, y_prob_calibrated)
    
    metrics['ks_stat_raw'] = ks_raw
    metrics['ks_pvalue_raw'] = p_raw
    metrics['ks_stat_calibrated'] = ks_cal
    metrics['ks_pvalue_calibrated'] = p_cal
    
    # Curvas de calibração
    fraction_pos_raw, mean_pred_raw = calibration_curve(
        y_true, y_prob_raw, n_bins=10, strategy='uniform'
    )
    fraction_pos_cal, mean_pred_cal = calibration_curve(
        y_true, y_prob_calibrated, n_bins=10, strategy='uniform'
    )
    
    metrics['calibration_raw'] = {
        'fraction_positives': fraction_pos_raw.tolist(),
        'mean_predicted': mean_pred_raw.tolist()
    }
    metrics['calibration_calibrated'] = {
        'fraction_positives': fraction_pos_cal.tolist(),
        'mean_predicted': mean_pred_cal.tolist()
    }
    
    return metrics

def plot_calibration(y_true, y_prob_raw, y_prob_calibrated, output_path):
    """Cria gráfico de calibração."""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Curvas de calibração
    fraction_pos_raw, mean_pred_raw = calibration_curve(
        y_true, y_prob_raw, n_bins=10, strategy='uniform'
    )
    fraction_pos_cal, mean_pred_cal = calibration_curve(
        y_true, y_prob_calibrated, n_bins=10, strategy='uniform'
    )
    
    # Plot 1: Curvas de calibração
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfeitamente calibrado')
    axes[0].plot(mean_pred_raw, fraction_pos_raw, 'o-', 
                label=f'Raw (Brier: {brier_score_loss(y_true, y_prob_raw):.4f})')
    axes[0].plot(mean_pred_cal, fraction_pos_cal, 's-', 
                label=f'Calibrated (Brier: {brier_score_loss(y_true, y_prob_calibrated):.4f})')
    axes[0].set_xlabel('Probabilidade Média Predita')
    axes[0].set_ylabel('Fração de Positivos')
    axes[0].set_title('Curva de Calibração')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Histogramas de probabilidades
    axes[1].hist(y_prob_raw, bins=20, alpha=0.5, label='Raw', density=True)
    axes[1].hist(y_prob_calibrated, bins=20, alpha=0.5, label='Calibrated', density=True)
    axes[1].set_xlabel('Probabilidade Predita')
    axes[1].set_ylabel('Densidade')
    axes[1].set_title('Distribuição de Probabilidades')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Salvar gráfico
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráfico de calibração salvo: {output_path}")

def check_go_nogo_criteria(metrics, min_ks_pvalue=0.05, max_brier=0.20):
    """Verifica critérios GO/NO-GO."""
    
    criteria = {
        'ks_test': metrics['ks_pvalue_calibrated'] >= min_ks_pvalue,
        'brier_score': metrics['brier_calibrated'] <= max_brier
    }
    
    all_pass = all(criteria.values())
    
    print("\n Critérios GO/NO-GO:")
    print(f"KS p-value ≥ {min_ks_pvalue}: {metrics['ks_pvalue_calibrated']:.4f} {'PASS' if criteria['ks_test'] else 'FAIL'}")
    print(f"Brier Score ≤ {max_brier}: {metrics['brier_calibrated']:.4f} {'PASS' if criteria['brier_score'] else 'FAIL'}")
    print(f"\n{'GO' if all_pass else 'NO-GO'}: {'Calibração aprovada' if all_pass else 'Calibração rejeitada'}")
    
    return all_pass, criteria

def main():
    parser = argparse.ArgumentParser(description='Calibração isotônica')
    parser.add_argument('--in', dest='input_file', required=True, 
                       help='Arquivo de predições de validação')
    parser.add_argument('--out', required=True, help='Arquivo de saída do calibrador')
    parser.add_argument('--min-ks', type=float, default=0.05, 
                       help='KS p-value mínimo (default: 0.05)')
    parser.add_argument('--max-brier', type=float, default=0.20,
                       help='Brier Score máximo (default: 0.20)')
    parser.add_argument('--plot', help='Arquivo de saída do gráfico')
    
    args = parser.parse_args()
    
    print(" APEX-Lite: Calibração Isotônica")
    print("=" * 40)
    
    # Carregar predições de validação
    df = load_validation_predictions(args.input_file)
    
    y_true = df['y_true'].values
    y_prob_raw = df['ensemble_proba'].values
    
    print(f" Dataset: {len(y_true):,} amostras")
    print(f" Target: {y_true.sum():,} positivos ({y_true.mean():.1%})")
    print(f" Prob range: [{y_prob_raw.min():.4f}, {y_prob_raw.max():.4f}]")
    
    # Ajustar calibração isotônica
    print("\n Ajustando calibração isotônica...")
    calibrator, y_prob_calibrated = fit_isotonic_calibration(y_true, y_prob_raw)
    
    # Avaliar calibração
    metrics = evaluate_calibration(y_true, y_prob_raw, y_prob_calibrated)
    
    print("\n Métricas de Calibração:")
    print(f"Brier Score (Raw):        {metrics['brier_raw']:.4f}")
    print(f"Brier Score (Calibrated): {metrics['brier_calibrated']:.4f}")
    print(f"Melhoria Brier:           {metrics['brier_improvement']:.4f}")
    print(f"KS p-value (Raw):         {metrics['ks_pvalue_raw']:.4f}")
    print(f"KS p-value (Calibrated):  {metrics['ks_pvalue_calibrated']:.4f}")
    
    # Verificar critérios GO/NO-GO
    go_decision, criteria = check_go_nogo_criteria(
        metrics, args.min_ks, args.max_brier
    )
    
    # Salvar calibrador
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(calibrator, args.out)
    print(f"\n Calibrador salvo: {args.out}")
    
    # Criar gráfico se solicitado
    if args.plot:
        plot_calibration(y_true, y_prob_raw, y_prob_calibrated, args.plot)
    
    # Salvar métricas
    metrics_file = args.out.replace('.joblib', '_metrics.yaml')
    import yaml
    with open(metrics_file, 'w') as f:
        yaml.dump({
            'metrics': metrics,
            'criteria': criteria,
            'go_decision': go_decision,
            'parameters': {
                'min_ks_pvalue': args.min_ks,
                'max_brier_score': args.max_brier
            }
        }, f, default_flow_style=False)
    print(f" Métricas salvas: {metrics_file}")
    
    print("\n Calibração isotônica concluída!")
    
    # Exit code baseado na decisão GO/NO-GO
    sys.exit(0 if go_decision else 1)

if __name__ == '__main__':
    main()