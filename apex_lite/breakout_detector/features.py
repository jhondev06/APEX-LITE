"""
Breakout Detector - Feature Engineering
Foco: compressão (squeeze) → expansão (breakout)

Baseado no principio de que 80% dos rompimentos sao falsos,
o objetivo é capturar as características que diferenciam
rompimentos reais de falsos:

1. Compressão prévia (squeeze) - essencial
2. Expansão de volatilidade
3. Confirmação de volume
4. Microestrutura de ordem
5. Contexto de regime
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from pathlib import Path


class BreakoutFeatures:
    """Gerador de features especializado em breakouts"""

    def __init__(self, config: dict):
        self.config = config
        self.feature_names: list = []

    def _atr(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.ewm(span=window).mean()

    def _rsi(self, close: pd.Series, window: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(span=window).mean()
        avg_loss = loss.ewm(span=window).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        return 100.0 - (100.0 / (1.0 + rs))

    def _bollinger_bands(self, close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        sma = close.rolling(window=window).mean()
        std = close.rolling(window=window).std()
        upper = sma + (std * num_std)
        lower = sma - (std * num_std)
        position = ((close - lower) / (upper - lower + 1e-10)).clip(0, 1)
        width = (upper - lower) / (sma + 1e-10)
        return pd.DataFrame({"bb_upper": upper, "bb_lower": lower, "bb_mid": sma,
                             "bb_position": position, "bb_width": width}, index=close.index)

    def _keltner_channels(self, high: pd.Series, low: pd.Series, close: pd.Series,
                           window: int = 20, atr_mult: float = 2.0) -> pd.DataFrame:
        ema = close.ewm(span=window).mean()
        atr = self._atr(high, low, close, window)
        upper = ema + (atr * atr_mult)
        lower = ema - (atr * atr_mult)
        width = (upper - lower) / (ema + 1e-10)
        return pd.DataFrame({"kc_upper": upper, "kc_lower": lower, "kc_mid": ema,
                             "kc_width": width}, index=close.index)

    def _hurst(self, close: pd.Series, window: int = 100) -> pd.Series:
        log_prices = np.log(close)
        def _hurst_chunk(ts):
            ts = ts.dropna()
            if len(ts) < 30:
                return 0.5
            lags = range(2, min(len(ts) // 4, 20))
            rs_vals = []
            for lag in lags:
                n = len(ts) // lag
                if n < 2:
                    continue
                chunks = np.array_split(ts.values, n)
                rs = []
                for c in chunks:
                    if len(c) < lag:
                        continue
                    dev = c - c.mean()
                    r = dev.cumsum().max() - dev.cumsum().min()
                    s = c.std()
                    if s > 0:
                        rs.append(r / s)
                if rs:
                    rs_vals.append((lag, np.mean(rs)))
            if len(rs_vals) < 3:
                return 0.5
            x = np.log([v[0] for v in rs_vals])
            y = np.log([v[1] for v in rs_vals])
            slope = np.polyfit(x, y, 1)[0]
            return max(0.0, min(1.0, slope))
        return log_prices.rolling(window=window).apply(_hurst_chunk, raw=False)

    def generate(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Gera todas as features de breakout.
        ohlcv deve ter colunas: open, high, low, close, volume
        """
        cfg = self.config["features"]
        df = pd.DataFrame(index=ohlcv.index)

        high, low, close, open_, volume = (
            ohlcv["high"], ohlcv["low"], ohlcv["close"],
            ohlcv["open"], ohlcv.get("volume", pd.Series(1, index=ohlcv.index))
        )

        # ==========================================
        # BLOCO 1: Squeeze / Compressão (core)
        # ==========================================
        bb = self._bollinger_bands(close, cfg["bb_period"], cfg["bb_std"])
        kc = self._keltner_channels(high, low, close, cfg["kc_period"], cfg["kc_atr_mult"])
        df["squeeze_ratio"] = bb["bb_width"] / (kc["kc_width"] + 1e-10)
        df["squeeze_on"] = (df["squeeze_ratio"] < 1.0).astype(int)
        df["squeeze_intensity"] = 1.0 - df["squeeze_ratio"].clip(0, 1)
        df["squeeze_duration"] = (
            df["squeeze_on"]
            .groupby((df["squeeze_on"] != df["squeeze_on"].shift()).cumsum())
            .cumsum()
        )

        # ==========================================
        # BLOCO 2: Expansão / Momento do rompimento
        # ==========================================
        atr = self._atr(high, low, close, cfg["atr_period"])
        df["atr_ratio"] = atr / (close + 1e-10)
        df["atr_expanding"] = (atr > atr.shift(5)).astype(int)
        df["atr_acceleration"] = (atr - atr.shift(5)) / (atr.shift(5) + 1e-10)
        df["bb_position"] = bb["bb_position"]
        df["bb_breakout_up"] = (close > bb["bb_upper"]).astype(int)
        df["bb_breakout_down"] = (close < bb["bb_lower"]).astype(int)
        df["kc_breakout_up"] = (close > kc["kc_upper"]).astype(int)
        df["kc_breakout_down"] = (close < kc["kc_lower"]).astype(int)

        # ==========================================
        # BLOCO 3: Momentum
        # ==========================================
        for p in cfg["momentum_periods"]:
            df[f"return_{p}"] = close.pct_change(p)
            df[f"momentum_{p}"] = (close / close.shift(p)) - 1
        df["rsi_14"] = self._rsi(close, 14)
        df["rsi_momentum"] = df["rsi_14"] - df["rsi_14"].shift(5)
        for p in [5, 10]:
            df[f"return_std_{p}"] = close.pct_change().rolling(p).std()
        df["volatility_20"] = close.pct_change().rolling(20).std()
        df["vol_expanding"] = (df["volatility_20"] > df["volatility_20"].shift(10)).astype(int)
        df["vol_ratio"] = df["volatility_20"] / (df["volatility_20"].shift(20) + 1e-10)

        # ==========================================
        # BLOCO 4: Volume (confirmação)
        # ==========================================
        if volume is not None and volume.sum() > 0:
            for p in cfg["volume_ma_periods"]:
                vol_ma = volume.rolling(p).mean()
                df[f"volume_ratio_{p}"] = volume / (vol_ma + 1e-10)
            df["volume_spike"] = (df["volume_ratio_20"] > 2.0).astype(int)
            df["volume_trend"] = volume.rolling(20).mean() / (volume.rolling(50).mean() + 1e-10)
            buy_volume = volume * ((close > open_).astype(int))
            sell_volume = volume * ((close < open_).astype(int))
            df["buy_volume_ratio"] = buy_volume.rolling(10).sum() / (volume.rolling(10).sum() + 1e-10)
            df["cvd"] = ((close.diff().apply(np.sign)) * volume).cumsum()
            df["cvd_momentum"] = df["cvd"] - df["cvd"].shift(10)
        else:
            for p in cfg["volume_ma_periods"]:
                df[f"volume_ratio_{p}"] = 1.0
            df["volume_spike"] = 0
            df["volume_trend"] = 1.0
            df["buy_volume_ratio"] = 0.5
            df["cvd"] = 0.0
            df["cvd_momentum"] = 0.0

        # ==========================================
        # BLOCO 5: Microestrutura
        # ==========================================
        df["spread"] = (high - low) / (close + 1e-10)
        df["spread_expanding"] = (df["spread"] > df["spread"].rolling(20).mean()).astype(int)
        df["body_ratio"] = (close - open_).abs() / (high - low + 1e-10)
        df["upper_shadow"] = (high - np.maximum(close, open_)) / (high - low + 1e-10)
        df["lower_shadow"] = (np.minimum(close, open_) - low) / (high - low + 1e-10)
        df["gap"] = (open_ - close.shift(1)) / (close.shift(1) + 1e-10)

        # ==========================================
        # BLOCO 6: Regime / Contexto
        # ==========================================
        df["hurst"] = self._hurst(close, cfg.get("hurst_window", 100))
        df["trending"] = (df["hurst"] > 0.55).astype(int)
        df["mean_reverting"] = (df["hurst"] < 0.45).astype(int)
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        df["trend_strength"] = (sma_20 - sma_50) / (sma_50 + 1e-10)
        df["uptrend"] = (sma_20 > sma_50).astype(int)
        df["downtrend"] = (sma_20 < sma_50).astype(int)

        # ==========================================
        # BLOCO 7: Cíclicos temporais (crypto 24/7)
        # ==========================================
        if isinstance(df.index, pd.DatetimeIndex):
            df["hour"] = df.index.hour
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
            df["day_of_week"] = df.index.dayofweek
            df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Limpeza
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.ffill(limit=5).bfill(limit=5)
        for col in df.columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0)

        self.feature_names = list(df.columns)
        return df
