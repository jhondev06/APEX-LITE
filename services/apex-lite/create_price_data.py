#!/usr/bin/env python3
"""
Create Price Data for Shadow Eval

Extrai dados de preços dos arquivos parquet existentes e cria os arquivos
necessários para o shadow_eval.py funcionar.

Usage:
    python create_price_data.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

def extract_price_data(symbol: str, input_dir: str, output_dir: str):
    """Extrai dados de preços de um arquivo parquet."""
    input_path = Path(input_dir) / f"{symbol}.parquet"
    output_path = Path(output_dir) / f"{symbol}_prices.parquet"
    
    print(f"Processando {symbol}...")
    
    if not input_path.exists():
        print(f" Arquivo não encontrado: {input_path}")
        return False
    
    try:
        # Carregar dados
        df = pd.read_parquet(input_path)
        print(f" Carregado: {len(df):,} registros")
        
        # Verificar colunas disponíveis
        print(f"Colunas disponíveis: {list(df.columns)[:10]}...")  # Primeiras 10
        
        # Tentar encontrar colunas de timestamp e preço
        timestamp_col = None
        price_col = None
        
        # Procurar coluna de timestamp
        for col in ['timestamp', 'ts', 'time', 'datetime']:
            if col in df.columns:
                timestamp_col = col
                break
        
        # Se não encontrar, usar o índice se for datetime
        if timestamp_col is None and isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            timestamp_col = df.columns[0]  # Primeira coluna (ex-índice)
        
        # Procurar coluna de preço
        for col in ['close', 'price', 'Close', 'CLOSE']:
            if col in df.columns:
                price_col = col
                break
        
        # Se não encontrar close, tentar outras opções
        if price_col is None:
            for col in ['open', 'high', 'low', 'Open', 'High', 'Low']:
                if col in df.columns:
                    price_col = col
                    print(f"Usando {col} como preço (close não encontrado)")
                    break
        
        if timestamp_col is None or price_col is None:
            print(f" Colunas necessárias não encontradas:")
            print(f"   Timestamp: {timestamp_col}")
            print(f"   Price: {price_col}")
            return False
        
        # Criar DataFrame de preços
        price_df = df[[timestamp_col, price_col]].copy()
        price_df.columns = ['ts', 'price']
        
        # Converter timestamp para milliseconds se necessário
        if price_df['ts'].dtype == 'object':
            price_df['ts'] = pd.to_datetime(price_df['ts'])
        
        if isinstance(price_df['ts'].iloc[0], pd.Timestamp):
            price_df['ts'] = price_df['ts'].astype('int64') // 1_000_000  # Convert to ms
        
        # Remover duplicatas e ordenar
        price_df = price_df.drop_duplicates(subset=['ts']).sort_values('ts')
        
        # Criar diretório de saída se não existir
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Salvar
        price_df.to_parquet(output_path, index=False)
        
        print(f"Salvo: {output_path}")
        print(f"Registros: {len(price_df):,}")
        print(f"Período: {pd.to_datetime(price_df['ts'].min(), unit='ms')} a {pd.to_datetime(price_df['ts'].max(), unit='ms')}")
        print(f"Preço médio: ${price_df['price'].mean():.2f}")
        print()
        
        return True
        
    except Exception as e:
        print(f" Erro ao processar {symbol}: {e}")
        return False

def main():
    """Função principal."""
    print("Criando arquivos de preços para Shadow Eval...\n")
    
    # Diretórios
    input_dir = "../../data/processed"
    output_dir = "data"
    
    # Símbolos para processar
    symbols = ['BTCUSDT', 'ETHUSDT']
    
    success_count = 0
    
    for symbol in symbols:
        if extract_price_data(symbol, input_dir, output_dir):
            success_count += 1
    
    print(f"Resumo: {success_count}/{len(symbols)} símbolos processados com sucesso")
    
    if success_count == len(symbols):
        print("Todos os arquivos de preços criados com sucesso!")
        print("Shadow Eval pronto para uso.")
    else:
        print("Alguns arquivos não puderam ser criados.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())