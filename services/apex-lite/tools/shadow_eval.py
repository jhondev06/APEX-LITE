#!/usr/bin/env python3
"""
Shadow Eval: Auditoria EV Diária

Lê sinais do outbox e calcula EV/PF por sessão (LON/NY) com H=60.
price_source: usa close[t+H] de um store local (parquet) já mantido.

Usage:
    python tools/shadow_eval.py --signals-dir signals/outbox --h 60 \
      --sessions LON,NY --out artifacts/SHADOW_METRICS.json
"""

import argparse
import json
import os
import glob
import pandas as pd
import numpy as np


def load_signals(d):
    """Lê sinais do outbox - jsonl 1 por arquivo"""
    rows = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        try:
            rows.append(json.loads(open(f, encoding="utf-8").read()))
        except:
            pass
    return pd.DataFrame(rows)


def session_of(ts):
    """UTC sessions: "07:00-11:30" & "13:00-20:00"""
    t = pd.to_datetime(ts, unit="ms", utc=True)
    h = t.hour + (t.minute / 60)
    return "LON" if (7 <= h < 11.5) else ("NY" if (13 <= h < 20) else "OFF")


def realized_ret(df_prices, sym, t0_ms, H=60):
    """Calcula retorno realizado H minutos após t0_ms"""
    t0 = pd.to_datetime(t0_ms, unit="ms", utc=True)
    t1 = t0 + pd.Timedelta(minutes=H)
    
    p0 = df_prices.loc[df_prices.index.get_indexer([t0], method='nearest')].price.values[0]
    p1 = df_prices.loc[df_prices.index.get_indexer([t1], method='nearest')].price.values[0]
    
    return (p1 - p0) / p0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-dir", required=True)
    ap.add_argument("--h", type=int, default=60)
    ap.add_argument("--sessions", default="LON,NY")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prices-btc", default="data/BTCUSDT_prices.parquet")
    ap.add_argument("--prices-eth", default="data/ETHUSDT_prices.parquet")
    args = ap.parse_args()
    
    sig = load_signals(args.signals_dir)
    if sig.empty:
        open(args.out, "w").write(json.dumps({"signals": 0}))
        return
    
    sig["session"] = sig["ts"].apply(session_of)
    
    # Carregar dados de preços
    px = {
        "BTCUSDT": pd.read_parquet(args.prices_btc).set_index("ts"),
        "ETHUSDT": pd.read_parquet(args.prices_eth).set_index("ts")
    }
    px["BTCUSDT"].index = pd.to_datetime(px["BTCUSDT"].index, unit="ms", utc=True)
    px["ETHUSDT"].index = pd.to_datetime(px["ETHUSDT"].index, unit="ms", utc=True)
    
    # Calcular retornos realizados
    rets = []
    for _, r in sig.iterrows():
        rr = realized_ret(px[r["symbol"]], r["symbol"], r["ts"], H=args.h)
        rr = rr if r["side"] == "BUY" else -rr
        rets.append(rr)
    
    sig["ret"] = rets
    
    # Calcular métricas por sessão
    out = {}
    for sess, df in sig.groupby("session"):
        if sess == "OFF":
            continue
        if len(df) == 0:
            continue
        
        ev = float(df["ret"].mean())
        wins = df["ret"][df["ret"] > 0]
        losses = df["ret"][df["ret"] < 0]
        
        if len(wins) > 0 and len(losses) > 0:
            pf = float(wins.mean() / abs(losses.mean() + 1e-9))
        else:
            pf = float('inf') if len(losses) == 0 else 0.0
        
        out[sess] = {
            "n": int(len(df)),
            "ev": ev,
            "pf": pf,
            "win": float((df["ret"] > 0).mean())
        }
    
    # Métricas globais
    out["global"] = {
        "n": int(len(sig)),
        "ev": float(sig["ret"].mean()),
        "win": float((sig["ret"] > 0).mean())
    }
    
    open(args.out, "w").write(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()