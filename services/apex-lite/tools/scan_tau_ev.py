#!/usr/bin/env python3
"""
# APEX-Lite: Otimização de τ por Expected Value

Otimiza thresholds de decisão (τ) baseado no Expected Value (EV) durante
as sessões de trading de Londres (LON) e Nova York (NY).

Critério GO/NO-GO:
- Platô claro: ΔEV ≤ 3% em ±0.02 ao redor do τ ótimo

Usage:
    python tools/scan_tau_ev.py \
        --preds artifacts/valid_preds.parquet \
        --sessions LON,NY \
        --lo 0.50 --hi 0.80 --step 0.01 \
        --out artifacts/tau_ev.csv
"""

import argparse
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, time
import warnings
warnings.filterwarnings('ignore')

# Configurar matplotlib
plt.switch_backend('Agg')
sns.set_style('whitegrid')

# Definir sessões de trading (UTC)
TRADING_SESSIONS = {
    'LON': {'start': time(7, 0), 'end': time(11, 30)},   # Londres: 07:00-11:30 UTC
    'NY': {'start': time(13, 0), 'end': time(20, 0)},    # Nova York: 13:00-20:00 UTC
    'ASIA': {'start': time(0, 0), 'end': time(6, 0)},    # Ásia: 00:00-06:00 UTC
    'ALL': {'start': time(0, 0), 'end': time(23, 59)}    # 24h
}

def load_validation_predictions(file_path: str) -> pd.DataFrame:
    """Carrega predições de validação."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    
    df = pd.read_parquet(file_path)
    
    # Converter timestamp para datetime se necessário
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
    elif not isinstance(df.index, pd.DatetimeIndex):
        # Criar timestamps dummy se não existirem
        df.index = pd.date_range('2021-01-01', periods=len(df), freq='1min')
    
    print(f"Predições carregadas: {len(df):,} amostras")
    print(f"Período: {df.index.min()} a {df.index.max()}")
    
    return df

def filter_by_session(df: pd.DataFrame, session: str) -> pd.DataFrame:
    """Filtra dados por sessão de trading."""
    if session not in TRADING_SESSIONS:
        raise ValueError(f"Sessão inválida: {session}. Opções: {list(TRADING_SESSIONS.keys())}")
    
    session_config = TRADING_SESSIONS[session]
    start_time = session_config['start']
    end_time = session_config['end']
    
    # Filtrar por horário UTC
    mask = (df.index.time >= start_time) & (df.index.time <= end_time)
    filtered_df = df[mask].copy()
    
    print(f"Sessão {session}: {len(filtered_df):,} amostras ({len(filtered_df)/len(df):.1%})")
    
    return filtered_df

def calculate_expected_value(y_true, y_prob, threshold, win_rate_base=0.55, 
                           avg_win=0.02, avg_loss=0.015):
    """Calcula Expected Value para um threshold específico."""
    
    # Gerar sinais baseados no threshold
    signals = (y_prob >= threshold).astype(int)
    
    if signals.sum() == 0:
        return 0.0, 0, 0.0, 0.0  # Nenhum sinal gerado
    
    # Calcular métricas de performance
    true_positives = ((signals == 1) & (y_true == 1)).sum()
    false_positives = ((signals == 1) & (y_true == 0)).sum()
    total_signals = signals.sum()
    
    if total_signals == 0:
        precision = 0.0
        win_rate = 0.0
    else:
        precision = true_positives / total_signals
        win_rate = precision  # Assumir que precision ≈ win rate
    
    # Ajustar win rate baseado na confiança
    confidence_boost = min(0.1, (threshold - 0.5) * 0.2)  # Boost até 10%
    adjusted_win_rate = min(0.8, win_rate + confidence_boost)
    
    # Calcular Expected Value
    # EV = (Win Rate × Avg Win) - (Loss Rate × Avg Loss)
    loss_rate = 1 - adjusted_win_rate
    expected_value = (adjusted_win_rate * avg_win) - (loss_rate * avg_loss)
    
    return expected_value, total_signals, adjusted_win_rate, precision

def scan_thresholds(df: pd.DataFrame, tau_range: np.ndarray, session: str):
    """Escaneia thresholds para encontrar EV ótimo."""
    
    results = []
    
    y_true = df['y_true'].values
    y_prob = df['ensemble_proba'].values
    
    print(f"Escaneando {len(tau_range)} thresholds para sessão {session}...")
    
    for tau in tau_range:
        ev, n_signals, win_rate, precision = calculate_expected_value(
            y_true, y_prob, tau
        )
        
        results.append({
            'session': session,
            'tau': tau,
            'expected_value': ev,
            'n_signals': n_signals,
            'win_rate': win_rate,
            'precision': precision,
            'signal_rate': n_signals / len(df) if len(df) > 0 else 0
        })
    
    results_df = pd.DataFrame(results)
    
    # Encontrar τ ótimo
    best_idx = results_df['expected_value'].idxmax()
    best_tau = results_df.loc[best_idx, 'tau']
    best_ev = results_df.loc[best_idx, 'expected_value']
    
    print(f"Sessão {session}: τ ótimo = {best_tau:.3f}, EV = {best_ev:.4f}")
    
    return results_df, best_tau, best_ev

def check_plateau_stability(results_df: pd.DataFrame, best_tau: float, 
                          tolerance=0.02, max_delta_pct=0.03):
    """Verifica se existe um platô estável ao redor do τ ótimo."""
    
    # Filtrar região ao redor do τ ótimo
    tau_min = best_tau - tolerance
    tau_max = best_tau + tolerance
    
    plateau_region = results_df[
        (results_df['tau'] >= tau_min) & 
        (results_df['tau'] <= tau_max)
    ].copy()
    
    if len(plateau_region) < 3:
        return False, 0.0, "Região de platô muito pequena"
    
    # Calcular variação percentual do EV na região
    ev_values = plateau_region['expected_value'].values
    ev_mean = ev_values.mean()
    ev_std = ev_values.std()
    
    if ev_mean == 0:
        return False, 0.0, "EV médio é zero"
    
    # Variação percentual máxima
    ev_range = ev_values.max() - ev_values.min()
    delta_pct = ev_range / abs(ev_mean) if ev_mean != 0 else float('inf')
    
    # Critério de estabilidade
    is_stable = delta_pct <= max_delta_pct
    
    status = "Platô estável" if is_stable else f"EV instável (Δ={delta_pct:.1%})"
    
    return is_stable, delta_pct, status

def plot_tau_optimization(results_dict: dict, output_path: str):
    """Cria gráfico da otimização de τ."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, (session, results_df) in enumerate(results_dict.items()):
        if i >= 4:  # Máximo 4 sessões
            break
            
        ax = axes[i]
        color = colors[i]
        
        # Plot EV vs τ
        ax.plot(results_df['tau'], results_df['expected_value'], 
               'o-', color=color, alpha=0.7, label=f'{session}')
        
        # Marcar τ ótimo
        best_idx = results_df['expected_value'].idxmax()
        best_tau = results_df.loc[best_idx, 'tau']
        best_ev = results_df.loc[best_idx, 'expected_value']
        
        ax.axvline(best_tau, color=color, linestyle='--', alpha=0.5)
        ax.scatter([best_tau], [best_ev], color=color, s=100, zorder=5)
        
        ax.set_xlabel('Threshold (τ)')
        ax.set_ylabel('Expected Value')
        ax.set_title(f'Sessão {session}\nτ ótimo: {best_tau:.3f}, EV: {best_ev:.4f}')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Remover subplots não utilizados
    for i in range(len(results_dict), 4):
        axes[i].remove()
    
    plt.tight_layout()
    
    # Salvar gráfico
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráfico de otimização salvo: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Otimização de τ por Expected Value')
    parser.add_argument('--preds', required=True, help='Arquivo de predições de validação')
    parser.add_argument('--sessions', default='LON,NY', help='Sessões separadas por vírgula')
    parser.add_argument('--lo', type=float, default=0.50, help='τ mínimo')
    parser.add_argument('--hi', type=float, default=0.80, help='τ máximo')
    parser.add_argument('--step', type=float, default=0.01, help='Passo do scan')
    parser.add_argument('--out', required=True, help='Arquivo CSV de saída')
    parser.add_argument('--plot', help='Arquivo de gráfico (opcional)')
    parser.add_argument('--auto-pick', help='Arquivo YAML para auto-pick de τ ótimo')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Otimização de τ por Expected Value")
    print("=" * 50)
    
    # Carregar predições
    df = load_validation_predictions(args.preds)
    
    # Definir range de thresholds
    tau_range = np.arange(args.lo, args.hi + args.step, args.step)
    print(f"Range de τ: {args.lo:.2f} a {args.hi:.2f} (step: {args.step:.3f})")
    print(f"Total de thresholds: {len(tau_range)}")
    
    # Processar sessões
    sessions = [s.strip().upper() for s in args.sessions.split(',')]
    print(f"Sessões: {', '.join(sessions)}")
    
    all_results = []
    results_dict = {}
    go_decisions = {}
    
    for session in sessions:
        print(f"\n{'='*20} SESSÃO {session} {'='*20}")
        
        # Filtrar dados por sessão
        session_df = filter_by_session(df, session)
        
        if len(session_df) == 0:
            print(f"Nenhum dado para sessão {session}")
            continue
        
        # Escanear thresholds
        results_df, best_tau, best_ev = scan_thresholds(session_df, tau_range, session)
        
        # Verificar estabilidade do platô
        is_stable, delta_pct, status = check_plateau_stability(results_df, best_tau)
        
        print(f"Estabilidade: {status}")
        print(f"Decisão: {'GO' if is_stable else 'NO-GO'}")
        
        # Armazenar resultados
        all_results.append(results_df)
        results_dict[session] = results_df
        go_decisions[session] = {
            'go': is_stable,
            'best_tau': best_tau,
            'best_ev': best_ev,
            'delta_pct': delta_pct,
            'status': status
        }
    
    # Consolidar resultados
    if all_results:
        final_results = pd.concat(all_results, ignore_index=True)
        
        # Salvar CSV
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        final_results.to_csv(args.out, index=False)
        print(f"\n Resultados salvos: {args.out}")
        
        # auto-pick: maior EV dentro do menor gradiente local (platô)
        if hasattr(args, 'auto_pick') and args.auto_pick:
            import yaml
            g = final_results.groupby("session")
            pick = {}
            for sess, x in g:
                x = x.sort_values("tau")
                x["grad"] = x["expected_value"].diff().abs().rolling(3, min_periods=1).mean()
                x = x.loc[x["grad"] <= (x["grad"].quantile(0.3))]  # platô: 30% grad mais baixo
                if len(x) > 0:
                    t = x.sort_values(["expected_value","tau"], ascending=[False,True]).head(1)["tau"].iloc[0]
                    pick[sess] = float(t)
            
            if pick:
                os.makedirs(os.path.dirname(args.auto_pick), exist_ok=True)
                with open(args.auto_pick, "w") as f:
                    yaml.safe_dump({"tau": pick}, f)
                print(f"Auto-pick salvo: {args.auto_pick}")
                for sess, tau in pick.items():
                    print(f"   {sess}: τ = {tau:.3f}")
        
        # Criar gráfico se solicitado
        if args.plot:
            plot_tau_optimization(results_dict, args.plot)
        
        # Resumo final
        print("\n" + "="*50)
        print("RESUMO FINAL")
        print("="*50)
        
        all_go = True
        for session, decision in go_decisions.items():
            status_icon = "OK" if decision['go'] else "NOK"
            print(f"{status_icon} {session}: τ={decision['best_tau']:.3f}, "
                  f"EV={decision['best_ev']:.4f}, Δ={decision['delta_pct']:.1%}")
            if not decision['go']:
                all_go = False
        
        print(f"\n{'GO GERAL' if all_go else 'NO-GO GERAL'}: "
              f"{'Todos os critérios atendidos' if all_go else 'Critérios não atendidos'}")
        
        # Exit code baseado na decisão geral
        sys.exit(0 if all_go else 1)
    
    else:
        print(" Nenhum resultado gerado")
        sys.exit(1)

if __name__ == '__main__':
    main()