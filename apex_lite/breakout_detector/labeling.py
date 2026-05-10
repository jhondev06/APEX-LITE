"""
Breakout Detector - Triple Barrier Labeling
Adaptado especificamente para rompimentos:

- Barreira de lucro: 2x ATR (rompimentos reais tendem a expandir forte)
- Barreira de stop: 1x ATR (stop mais justo, falsos rompimentos revertem rápido)
- Barreira de tempo: 60 barras (1h em timeframe 1m)
- Embargo: evita overlapping de labels

Label = 1: rompimento real (atingiu profit antes de stop/tempo)
Label = 0: rompimento falso (atingiu stop/tempo antes de profit)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


class BreakoutLabeler:
    """Labeling triple-barrier especializado em breakouts"""

    def __init__(self, config: dict):
        cfg = config["labeling"]
        self.horizon = cfg["horizon_bars"]
        self.profit_mult = cfg["profit_atr_mult"]
        self.stop_mult = cfg["stop_atr_mult"]
        self.embargo_bars = cfg["embargo_bars"]
        self.min_return = cfg["min_return_bps"] / 10000.0

    def _atr(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.ewm(span=window).mean()

    def label(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Gera labels de breakout a partir de OHLCV (vetorizado).
        """
        close = ohlcv["close"].values
        high = ohlcv["high"].values
        low = ohlcv["low"].values
        index = ohlcv.index
        atr_vals = self._atr(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14).values
        n = len(ohlcv)
        h = self.horizon
        results = []

        idx_map = {idx: i for i, idx in enumerate(index)}

        for i in range(n - h):
            if pd.isna(atr_vals[i]) or atr_vals[i] <= 0:
                continue

            entry_price = close[i]
            profit_bar = entry_price + self.profit_mult * atr_vals[i]
            stop_bar = entry_price - self.stop_mult * atr_vals[i]
            end = min(i + h + 1, n)

            high_slice = high[i+1:end]
            low_slice = low[i+1:end]

            profit_hit = np.where(high_slice >= profit_bar)[0]
            stop_hit = np.where(low_slice <= stop_bar)[0]

            if len(profit_hit) > 0 and len(stop_hit) > 0:
                if profit_hit[0] < stop_hit[0]:
                    j = profit_hit[0]; barrier = "profit"; label = 1; exit_px = profit_bar
                else:
                    j = stop_hit[0]; barrier = "stop"; label = 0; exit_px = stop_bar
            elif len(profit_hit) > 0:
                j = profit_hit[0]; barrier = "profit"; label = 1; exit_px = profit_bar
            elif len(stop_hit) > 0:
                j = stop_hit[0]; barrier = "stop"; label = 0; exit_px = stop_bar
            else:
                j = end - i - 2
                exit_px = close[i + 1 + j]
                barrier = "time"
                ret = (exit_px - entry_price) / (entry_price + 1e-10)
                if ret > self.min_return:
                    label = 1
                elif ret < -self.min_return:
                    label = 0
                else:
                    continue

            exit_time = index[i + 1 + j]
            ret_pct = (exit_px - entry_price) / (entry_price + 1e-10)

            results.append({
                "timestamp": index[i],
                "entry_price": entry_price,
                "exit_price": exit_px,
                "exit_time": exit_time,
                "barrier_hit": barrier,
                "label": label,
                "return_pct": ret_pct,
                "holding_bars": j + 1,
                "profit_barrier": profit_bar,
                "stop_barrier": stop_bar,
            })

        labels_df = pd.DataFrame(results)
        if labels_df.empty:
            return labels_df

        labels_df.set_index("timestamp", inplace=True)
        labels_df.sort_index(inplace=True)
        labels_df = self._apply_embargo(labels_df)

        print(f"[Labeler] {len(labels_df)} labels | "
              f"reais={(labels_df['label'].mean()*100):.1f}% | "
              f"profit={(labels_df['barrier_hit']=='profit').mean()*100:.1f}% | "
              f"stop={(labels_df['barrier_hit']=='stop').mean()*100:.1f}% | "
              f"time={(labels_df['barrier_hit']=='time').mean()*100:.1f}%")
        return labels_df

    def _apply_embargo(self, labels: pd.DataFrame) -> pd.DataFrame:
        if self.embargo_bars <= 0 or labels.empty:
            return labels
        labels_sorted = labels.sort_index()
        keep = []
        last_exit_idx = -self.embargo_bars - 1
        for idx, row in labels_sorted.iterrows():
            current_idx = labels_sorted.index.get_loc(idx)
            if current_idx >= last_exit_idx + self.embargo_bars:
                keep.append(idx)
                exit_idx = labels_sorted.index.get_loc(row["exit_time"]) if row["exit_time"] in labels_sorted.index else current_idx
                last_exit_idx = exit_idx
        result = labels_sorted.loc[keep]
        return result
