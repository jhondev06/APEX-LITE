#!/usr/bin/env python3
"""
Script de diagnóstico para verificar labels
"""

import pandas as pd
import numpy as np
from pathlib import Path

def debug_labels():
    """Debugar labels dos dados processados."""
    
    data_dir = Path("data/processed")
    
    for symbol in ["BTCUSDT", "ETHUSDT"]:
        print(f"\n=== {symbol} ===")
        
        # Carregar labels
        labels_path = data_dir / f"{symbol}_labels.parquet"
        if not labels_path.exists():
            print(f"Arquivo não encontrado: {labels_path}")
            continue
            
        labels = pd.read_parquet(labels_path)
        print(f"Shape: {labels.shape}")
        print(f"Colunas: {list(labels.columns)}")
        
        if 'label' in labels.columns:
            print(f"Tipo da coluna label: {labels['label'].dtype}")
            print(f"Labels únicos: {labels['label'].unique()}")
            print(f"Distribuição:")
            print(labels['label'].value_counts())
            
            # Testar filtro Hold
            if labels['label'].dtype == 'object':
                filtered = labels[labels['label'] != 'hold']
            else:
                filtered = labels[labels['label'] != 1]
            
            print(f"\nApós filtrar Hold:")
            print(f"Shape: {filtered.shape}")
            if len(filtered) > 0:
                print(f"Labels únicos: {filtered['label'].unique()}")
                print(f"Distribuição:")
                print(filtered['label'].value_counts())
            else:
                print("Nenhum dado restante após filtrar Hold!")
        else:
            print("Coluna 'label' não encontrada!")
            print(f"Primeiras linhas:")
            print(labels.head())

if __name__ == "__main__":
    debug_labels()