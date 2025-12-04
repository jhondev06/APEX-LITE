#!/usr/bin/env python3
"""
APEX-Lite Health Check

Verifica integridade do sistema:
- τ=0.510 fixado
- Outbox existente
- Modelo isotônico presente
- Configurações válidas

Usage:
    python tools/health_check.py
"""

import os
import sys
import yaml
from pathlib import Path
import pandas as pd


def main():
    """Executa verificação de saúde do sistema."""
    errs = []
    
    try:
        # Verificar config principal
        config_path = "configs/system.yaml"
        if not os.path.exists(config_path):
            errs.append("system.yaml ausente")
            print("HEALTH ERROR: system.yaml não encontrado")
            sys.exit(1)
        
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        
        # Verificar τ=0.510
        tau_auto = cfg.get("thresholds", {}).get("tau_auto")
        if tau_auto != 0.510:
            errs.append(f"tau_auto != 0.510 (atual: {tau_auto})")
        
        # Verificar outbox
        outbox_path = cfg.get("outputs", {}).get("file_outbox", "signals/outbox")
        if not os.path.isdir(outbox_path):
            errs.append("outbox ausente")
            # Criar outbox se não existir
            os.makedirs(outbox_path, exist_ok=True)
            print(f"Outbox criado: {outbox_path}")
        
        # Verificar modelo isotônico
        isotonic_path = cfg.get("calibration", {}).get("isotonic_path", "models/apex_isotonic.joblib")
        if not os.path.exists(isotonic_path):
            errs.append("isotonic ausente")
        
        # Verificar símbolos
        symbols = cfg.get("data", {}).get("symbols", [])
        if not symbols or len(symbols) == 0:
            errs.append("símbolos não configurados")
        
        # Verificar mode
        mode = cfg.get("system", {}).get("mode")
        if mode != "signal-only":
            errs.append(f"mode != signal-only (atual: {mode})")
        
        # Verificar estrutura de diretórios
        required_dirs = ["logs", "artifacts", "models", "signals"]
        for dir_name in required_dirs:
            if not os.path.exists(dir_name):
                os.makedirs(dir_name, exist_ok=True)
                print(f"Diretório criado: {dir_name}")
        
        # Verificar arquivos críticos
        critical_files = [
            "signal_loop.py",
            "shadow_control.py",
            "tools/shadow_eval.py",
            "tools/preflight_isolation.sh"
        ]
        
        for file_path in critical_files:
            if not os.path.exists(file_path):
                errs.append(f"arquivo crítico ausente: {file_path}")
        
        # Resultado final
        if errs:
            print("HEALTH ERROR:")
            for err in errs:
                print(f"  - {err}")
            sys.exit(1)
        else:
            print("HEALTH OK")
            print("τ=0.510 configurado")
            print(f"Outbox: {outbox_path}")
            print(f"Isotônica: {isotonic_path}")
            print(f"Mode: {mode}")
            print(f"Símbolos: {', '.join(symbols)}")
            sys.exit(0)
    
    except Exception as e:
        print(f"HEALTH ERROR: Exceção durante verificação: {e}")
        sys.exit(1)


def check_feature_schema() -> bool:
    """Verifica se o schema de features atual corresponde ao esperado pelos artifacts."""
    try:
        # Tentar carregar features e nomes esperados
        feature_paths = [
            'data/processed/BTCUSDT_features.parquet',
            'data/processed/ETHUSDT_features.parquet'
        ]
        name_paths = [
            'data/processed/BTCUSDT_feature_names.txt',
            'data/processed/ETHUSDT_feature_names.txt'
        ]
        df = None
        for p in feature_paths:
            if os.path.exists(p):
                df = pd.read_parquet(p)
                break
        expected = None
        for p in name_paths:
            if os.path.exists(p):
                with open(p, 'r', encoding='utf-8') as f:
                    expected = [line.strip() for line in f.readlines() if line.strip()]
                break
        if df is None or expected is None:
            print("Feature schema: arquivos não encontrados para verificação")
            return False
        actual = list(df.columns)
        missing = [f for f in expected if f not in actual]
        extra = [f for f in actual if f not in expected]
        if not missing and not extra and actual[:10] == expected[:10]:
            print("Feature schema: OK")
            return True
        print("Feature schema: NOK")
        if missing:
            print(f"  Faltando: {missing[:10]}{' ...' if len(missing)>10 else ''}")
        if extra:
            print(f"  Extras: {extra[:10]}{' ...' if len(extra)>10 else ''}")
        return False
    except Exception as e:
        print(f"Feature schema: erro na verificação: {e}")
        return False


if __name__ == "__main__":
    print("Verificando schema de features...")
    schema_ok = check_feature_schema()
    main()