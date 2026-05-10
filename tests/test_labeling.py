"""Testes para BreakoutLabeler — Triple Barrier Labeling"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from breakout_detector.labeling import BreakoutLabeler


@pytest.fixture
def config():
    return {
        "labeling": {
            "horizon_bars": 10,
            "profit_atr_mult": 2.0,
            "stop_atr_mult": 1.0,
            "embargo_bars": 0,
            "min_return_bps": 5,
        }
    }


@pytest.fixture
def uptrend_data():
    """OHLCV com tendência de alta forte (close sobe 20% em 200 barras)"""
    n = 200
    rng = np.random.default_rng(42)
    base = 50000
    trend = np.linspace(0, 10000, n)
    noise = rng.normal(0, 200, n)
    close = base + trend + noise

    high = close + rng.uniform(50, 300, n)
    low = close - rng.uniform(50, 300, n)
    open_ = close - rng.uniform(-100, 100, n)
    volume = rng.uniform(100, 1000, n)

    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def ranging_data():
    """OHLCV lateral (range-bound)"""
    n = 200
    rng = np.random.default_rng(42)
    close = 50000 + rng.normal(0, 150, n)
    high = close + rng.uniform(50, 200, n)
    low = close - rng.uniform(50, 200, n)
    open_ = close - rng.uniform(-50, 50, n)
    volume = rng.uniform(100, 1000, n)

    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class TestBreakoutLabeler:
    def test_labels_are_binary(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        assert not labels.empty, "Deve gerar labels"
        assert set(labels["label"].unique()).issubset({0, 1}), "Labels devem ser 0 ou 1"

    def test_labels_have_required_columns(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        required = [
            "entry_price", "exit_price", "exit_time", "barrier_hit",
            "label", "return_pct", "holding_bars", "profit_barrier", "stop_barrier",
        ]
        for col in required:
            assert col in labels.columns, f"Coluna '{col}' em falta"

    def test_holding_bars_within_horizon(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        max_holding = labels["holding_bars"].max()
        assert max_holding <= config["labeling"]["horizon_bars"], (
            f"Holding max ({max_holding}) excede horizon ({config['labeling']['horizon_bars']})"
        )

    def test_barrier_hit_values(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        valid_barriers = {"profit", "stop", "time"}
        actual = set(labels["barrier_hit"].unique())
        assert actual.issubset(valid_barriers), f"Barreiras inesperadas: {actual}"

    def test_profit_barrier_above_entry(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        assert (labels["profit_barrier"] > labels["entry_price"]).all(), (
            "Profit barrier deve estar acima do entry price"
        )

    def test_stop_barrier_below_entry(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        assert (labels["stop_barrier"] < labels["entry_price"]).all(), (
            "Stop barrier deve estar abaixo do entry price"
        )

    def test_uptrend_has_more_real_breakouts(self, config, uptrend_data, ranging_data):
        """Em tendência de alta deve haver mais breakouts reais do que em lateral"""
        labeler = BreakoutLabeler(config)
        trend_labels = labeler.label(uptrend_data)
        range_labels = labeler.label(ranging_data)
        assert trend_labels["label"].mean() > range_labels["label"].mean(), (
            "Tendência de alta deve produzir mais labels positivos que mercado lateral"
        )

    def test_empty_data_returns_empty_df(self, config):
        labeler = BreakoutLabeler(config)
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = labeler.label(empty)
        assert result.empty

    def test_short_data_returns_empty(self, config):
        labeler = BreakoutLabeler(config)
        short = pd.DataFrame({
            "open": [100], "high": [105], "low": [95], "close": [100], "volume": [500],
        })
        result = labeler.label(short)
        assert result.empty


class TestEmbargo:
    def test_embargo_reduces_labels(self, config, uptrend_data):
        cfg = config.copy()
        cfg["labeling"] = {**config["labeling"], "embargo_bars": 5}
        labeler_no_emb = BreakoutLabeler(config)
        labeler_emb = BreakoutLabeler(cfg)

        no_emb = labeler_no_emb.label(uptrend_data)
        with_emb = labeler_emb.label(uptrend_data)

        assert len(with_emb) <= len(no_emb), (
            f"Embargo deve reduzir labels: {len(with_emb)} vs {len(no_emb)}"
        )

    def test_embargo_zero_does_nothing(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        assert not labels.empty

    def test_labels_index_is_monotonic(self, config, uptrend_data):
        labeler = BreakoutLabeler(config)
        labels = labeler.label(uptrend_data)
        assert labels.index.is_monotonic_increasing, "Índice deve ser monotónico"


class TestMinReturn:
    def test_min_return_filters_tiny_moves(self, config, ranging_data):
        cfg_low = config.copy()
        cfg_low["labeling"] = {**config["labeling"], "min_return_bps": 200}

        cfg_high = config.copy()
        cfg_high["labeling"] = {**config["labeling"], "min_return_bps": 5}

        low = BreakoutLabeler(cfg_low).label(ranging_data)
        high = BreakoutLabeler(cfg_high).label(ranging_data)

        assert len(low) <= len(high), (
            "Min return maior deve produzir menos labels (filtra time exits)"
        )
