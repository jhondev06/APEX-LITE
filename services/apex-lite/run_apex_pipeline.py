#!/usr/bin/env python3
"""
APEX-Lite: Pipeline Completo

Script de exemplo que executa todo o pipeline do APEX-Lite conforme Train.md:
1. Predições de validação
2. Calibração isotônica
3. Otimização de τ por EV
4. Aplicação de τ
5. Backtest
6. Relatório
7. Sistema de sinais (se GO)

Usage:
    python run_apex_pipeline.py [--skip-validation] [--enable-signals]
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime

def run_command(cmd: str, description: str, check_exit_code: bool = True) -> bool:
    """Executa comando e retorna sucesso."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Comando: {cmd}")
    print()
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False)
        
        if check_exit_code and result.returncode != 0:
            print(f"\nFALHA: {description}")
            print(f"Exit code: {result.returncode}")
            return False
        else:
            print(f"\nSUCESSO: {description}")
            return True
            
    except Exception as e:
        print(f"\nERRO: {description}")
        print(f"Exceção: {e}")
        return False

def check_file_exists(filepath: str) -> bool:
    """Verifica se arquivo existe."""
    exists = os.path.exists(filepath)
    status = "OK" if exists else "NOK"
    print(f"{status} {filepath}")
    return exists

def load_backtest_metrics(filepath: str) -> dict:
    """Carrega métricas do backtest."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Erro ao carregar métricas: {e}")

def check_go_nogo_criteria(metrics: dict) -> bool:
    """Verifica critérios GO/NO-GO."""
    if not metrics:
        return False
    
    criteria = {
        'profit_factor': metrics.get('profit_factor', 0) >= 1.4,
        'sharpe_ratio': metrics.get('sharpe_ratio', 0) >= 1.5,
        'max_drawdown': metrics.get('max_drawdown', 1) <= 0.08,
        'win_rate': metrics.get('win_rate', 0) >= 0.52,
        'total_trades': metrics.get('total_trades', 0) >= 200
    }
    
    all_pass = all(criteria.values())
    
    print("Critérios GO/NO-GO:")
    for criterion, passed in criteria.items():
        status = "OK" if passed else "NOK"
        value = metrics.get(criterion, 0)
        print(f"{status} {criterion}: {value}")
    
    return all_pass

def main():
    parser = argparse.ArgumentParser(description='Pipeline completo APEX-Lite')
    parser.add_argument('--skip-validation', action='store_true', 
                       help='Pular geração de predições se já existirem')
    parser.add_argument('--enable-signals', action='store_true',
                       help='Iniciar sistema de sinais se GO')
    parser.add_argument('--dry-run', action='store_true',
                       help='Apenas mostrar comandos sem executar')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Pipeline Completo")
    print("=" * 50)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Diretório: {os.getcwd()}")
    print("=" * 50)
    
    # Verificar se estamos no diretório correto
    if not os.path.exists('configs/system.yaml'):
        print("Execute este script de dentro do diretório services/apex-lite/")
        sys.exit(1)
    
    # Lista de comandos do pipeline
    pipeline_steps = [
        {
            'name': 'Predições de Validação',
            'cmd': 'python tools/make_valid_preds.py --cfg configs/training.yaml --out artifacts/valid_preds.parquet',
            'skip_condition': lambda: args.skip_validation and os.path.exists('artifacts/valid_preds.parquet'),
            'required': True
        },
        {
            'name': 'Calibração Isotônica',
            'cmd': 'python tools/calibrate_isotonic.py --in artifacts/valid_preds.parquet --out models/apex_isotonic.joblib --min-ks 0.05 --plot artifacts/calibration_plot.png',
            'skip_condition': lambda: False,
            'required': True
        },
        {
            'name': 'Otimização de τ por EV',
            'cmd': 'python tools/scan_tau_ev.py --preds artifacts/valid_preds.parquet --sessions LON,NY --lo 0.50 --hi 0.80 --step 0.01 --out artifacts/tau_ev.csv',
            'skip_condition': lambda: False,
            'required': True
        },
        {
            'name': 'Aplicar τ na Config',
            'cmd': 'python tools/apply_tau.py --tau artifacts/tau_ev.csv --cfg configs/system.yaml',
            'skip_condition': lambda: False,
            'required': True
        },
        {
            'name': 'Backtest com Custos',
            'cmd': 'python backtest.py --cfg configs/backtest.yaml --out artifacts/bt_metrics.json',
            'skip_condition': lambda: False,
            'required': True
        },
        {
            'name': 'Relatório de Backtest',
            'cmd': 'python tools/summarize_bt.py --in artifacts/bt_metrics.json --out artifacts/BT_SUMMARY.md',
            'skip_condition': lambda: False,
            'required': False
        }
    ]
    
    # Executar pipeline
    success_count = 0
    total_steps = len(pipeline_steps)
    
    for i, step in enumerate(pipeline_steps, 1):
        print(f"\nPasso {i}/{total_steps}: {step['name']}")
        
        # Verificar se deve pular
        if step['skip_condition']():
            print(f"Pulando: {step['name']} (já existe)")
            success_count += 1
            continue
        
        # Executar comando
        if args.dry_run:
            print(f"[DRY RUN] {step['cmd']}")
            success_count += 1
        else:
            success = run_command(step['cmd'], step['name'], step['required'])
            
            if success:
                success_count += 1
            elif step['required']:
                print("Pipeline interrompido: falha em passo obrigatório")
                sys.exit(1)
    
    # Verificar arquivos gerados
    print("\n" + "="*60)
    print("Verificação de Arquivos Gerados")
    print("="*60)
    
    expected_files = [
        'artifacts/valid_preds.parquet',
        'models/apex_isotonic.joblib',
        'artifacts/tau_ev.csv',
        'artifacts/bt_metrics.json',
        'artifacts/BT_SUMMARY.md'
    ]
    
    files_ok = 0
    for filepath in expected_files:
        if check_file_exists(filepath):
            files_ok += 1
    
    print(f"\nArquivos: {files_ok}/{len(expected_files)} gerados")
    
    # Verificar critérios GO/NO-GO
    if os.path.exists('artifacts/bt_metrics.json'):
        print("\n" + "="*60)
        print("Análise GO/NO-GO")
        print("="*60)
        
        metrics = load_backtest_metrics('artifacts/bt_metrics.json')
        go_decision = check_go_nogo_criteria(metrics)
        
        print(f"Decisão: {'GO' if go_decision else 'NO-GO'}")
        
        if go_decision:
            print("Todos os critérios atendidos!")
            print("Próximos passos:")
            print("   1. Revisar BT_SUMMARY.md")
            print("   2. Considerar shadow trading por 24-48h")
            
            if args.enable_signals and not args.dry_run:
                print("Iniciando sistema de sinais...")
                print("Pressione Ctrl+C para parar")
                time.sleep(3)
                
                signal_cmd = "python signal_loop.py --cfg configs/system.yaml --outdir signals/outbox --interval 5"
                run_command(signal_cmd, "Sistema de Sinais", check_exit_code=False)
            
        else:
            print("Critérios não atendidos")
            print("Ações recomendadas:")
            print("   1. Revisar parâmetros dos modelos")
            print("   2. Ajustar configurações de risco")
            print("   3. Considerar período maior de backtest")
            print("   4. Re-avaliar feature engineering")
    
    # Resumo final
    print("\n" + "="*60)
    print("RESUMO FINAL")
    print("="*60)
    print(f"Passos concluídos: {success_count}/{total_steps}")
    print(f"Arquivos gerados: {files_ok}/{len(expected_files)}")
    
    if os.path.exists('artifacts/bt_metrics.json'):
        metrics = load_backtest_metrics('artifacts/bt_metrics.json')
        if metrics:
            print(f"Retorno: {metrics.get('total_return', 0):.1%}")
            print(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
            print(f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f}")
            print(f"Max DD: {metrics.get('max_drawdown', 0):.1%}")
            print(f"Win Rate: {metrics.get('win_rate', 0):.1%}")
            print(f"Trades: {metrics.get('total_trades', 0):,}")
    
    print(f"Pipeline concluído em {datetime.now().strftime('%H:%M:%S')}")
    print("\nMantra: APEX-Lite decide (CRYPTO, isolado). Sem entrelaçar nada.")
    
    if success_count == total_steps:
        print("Pipeline executado com sucesso!")
        sys.exit(0)
    else:
        print("Pipeline concluído com avisos")
        sys.exit(1)

if __name__ == '__main__':
    main()