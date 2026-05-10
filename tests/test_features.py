"""Testes para BreakoutFeatures — Feature Engineering"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from breakout_detector.features import BreakoutFeatures


@pytest.fixture
def config():
    return {
        "features": {
            "bb_period": 20,
            "bb_std": 2.0,
            "kc_period": 20,
            "kc_atr_mult": 2.0,
            "atr_period": 14,
            "momentum_periods": [5, 10],
            "volume_ma_periods": [5, 20],
            "hurst_window": 100,
        }
    }


@pytest.fixture
def ohlcv():
    """Dados sintéticos com squeeze → expansão"""
    n = 300
    rng = np.random.default_rng(42)

    # Fase 1: compressão (baixa volatilidade)
    base = 50000
    close1 = base + rng.normal(0, 50, n // 2)
    # Fase 2: expansão (alta volatilidade)
    close2 = base + 1500 + rng.normal(0, 300, n // 2)
    close = np.concatenate([close1, close2])

    high = close + rng.uniform(50, 400, n)
    low = close - rng.uniform(50, 400, n)
    open_ = close - rng.uniform(-100, 100, n)
    volume = np.concatenate([
        rng.uniform(50, 200, n // 2),
        rng.uniform(200, 1000, n // 2),
    ])

    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class TestBreakoutFeatures:
    def test_returns_dataframe(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty

    def test_same_index_as_input(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert result.index.equals(ohlcv.index)

    def test_feature_names_populated(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        feats.generate(ohlcv)
        assert len(feats.feature_names) > 0
        assert all(isinstance(n, str) for n in feats.feature_names)

    def test_no_inf_values(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert not result.isin([np.inf, -np.inf]).any().any(), "Valores infinitos encontrados"

    def test_no_nan_after_cleanup(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert not result.isna().any().any(), "NaN após limpeza"

    def test_squeeze_features_exist(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        squeeze_cols = ["squeeze_ratio", "squeeze_on", "squeeze_intensity", "squeeze_duration"]
        for col in squeeze_cols:
            assert col in result.columns, f"Coluna squeeze '{col}' em falta"

    def test_squeeze_on_is_binary(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert set(result["squeeze_on"].unique()).issubset({0, 1})

    def test_rsi_in_valid_range(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert result["rsi_14"].between(0, 100).all(), "RSI deve estar entre 0 e 100"

    def test_bb_position_clipped(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert result["bb_position"].between(0, 1).all(), "BB position deve estar entre 0 e 1"

    def test_volume_features_when_volume_present(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        vol_cols = ["volume_ratio_5", "volume_ratio_20", "volume_spike", "volume_trend"]
        for col in vol_cols:
            assert col in result.columns, f"Coluna volume '{col}' em falta"

    def test_hurst_in_valid_range(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        assert result["hurst"].between(0, 1).all(), "Hurst deve estar entre 0 e 1"

    def test_cyclical_features_when_datetime_index(self, config, ohlcv):
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        cyclical = ["hour", "hour_sin", "hour_cos", "day_of_week", "day_sin", "day_cos"]
        for col in cyclical:
            assert col in result.columns, f"Coluna cíclica '{col}' em falta"

    def test_squeeze_detected_before_expansion(self, config, ohlcv):
        """Na primeira metade dos dados (compressão), squeeze deve estar mais ativo"""
        feats = BreakoutFeatures(config)
        result = feats.generate(ohlcv)
        n = len(result)
        first_half = result.iloc[: n // 2]
        second_half = result.iloc[n // 2 :]
        assert first_half["squeeze_intensity"].mean() > second_half["squeeze_intensity"].mean(), (
            "Squeeze intensity deve ser maior na fase de compressão"
        )

    def test_no_volume_data_handled(self, config, ohlcv):
        no_vol = ohlcv.drop(columns=["volume"])
        feats = BreakoutFeatures(config)
        result = feats.generate(no_vol)
        assert "volume_ratio_5" in result.columns
        assert (result["volume_ratio_5"] - 1.0).abs().max() < 1e-9
        assert not result.isna().any().any()
