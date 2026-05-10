"""Testes para RiskManager — Gestão de Risco"""

import numpy as np
import pandas as pd
import pytest
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from apex_lite.risk.risk_manager import RiskManager, PositionInfo, RiskEvent, RiskLevel
from apex_lite.utils.config import Config


@pytest.fixture
def config():
    return Config("config.yaml")


@pytest.fixture
def risk_manager(config):
    return RiskManager(config)


@pytest.fixture
def sample_position():
    return PositionInfo(
        symbol="BTCUSDT",
        side=1,
        size=0.1,
        entry_price=50000.0,
        current_price=51000.0,
        unrealized_pnl=100.0,
        unrealized_pnl_pct=0.02,
        duration_hours=1.0,
        confidence=0.75,
    )


class TestPositionInfo:
    def test_entry_time_auto_populated(self):
        """Bug fix: entry_time deve ser auto-populado via __post_init__"""
        before = datetime.now()
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=51000.0, unrealized_pnl=100.0, unrealized_pnl_pct=0.02,
            duration_hours=0.0, confidence=0.75,
        )
        after = datetime.now()
        assert pos.entry_time is not None, "entry_time não foi populado"
        assert before <= pos.entry_time <= after, (
            f"entry_time deve ser agora. before={before} entry={pos.entry_time} after={after}"
        )

    def test_entry_time_respected_when_provided(self):
        """Se entry_time for fornecido explicitamente, deve ser respeitado"""
        explicit_time = datetime(2024, 6, 15, 10, 30)
        pos = PositionInfo(
            symbol="ETHUSDT", side=-1, size=0.05, entry_price=3000.0,
            current_price=2950.0, unrealized_pnl=25.0, unrealized_pnl_pct=0.0167,
            duration_hours=0.0, confidence=0.80, entry_time=explicit_time,
        )
        assert pos.entry_time == explicit_time, "entry_time explícito deve ser preservado"

    def test_entry_time_is_datetime(self, sample_position):
        assert isinstance(sample_position.entry_time, datetime), (
            "entry_time deve ser datetime"
        )


class TestRiskManagerInit:
    def test_initial_state(self, risk_manager):
        assert risk_manager.emergency_stop is False
        assert risk_manager.consecutive_losses == 0
        assert risk_manager.daily_trades == 0
        assert risk_manager.risk_multiplier == 1.0
        assert len(risk_manager.positions) == 0

    def test_config_limits_loaded(self, risk_manager):
        assert risk_manager.max_daily_risk > 0
        assert risk_manager.max_position_size > 0
        assert risk_manager.max_consecutive_losses > 0
        assert risk_manager.max_positions > 0


class TestCanOpenPosition:
    def test_approves_valid_position(self, risk_manager):
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert ok, f"Posição válida devia ser aprovada: {reason}"

    def test_rejects_during_emergency_stop(self, risk_manager):
        risk_manager._trigger_emergency_stop("test")
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "emergency" in reason.lower()

    def test_rejects_during_cooldown(self, risk_manager):
        risk_manager.cooldown_until = datetime.now() + timedelta(hours=2)
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "cooldown" in reason.lower()

    def test_rejects_duplicate_symbol(self, risk_manager):
        risk_manager.positions["BTCUSDT"] = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75,
        )
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "already exists" in reason.lower()

    def test_rejects_when_max_positions_reached(self, risk_manager):
        for i in range(risk_manager.max_positions):
            risk_manager.positions[f"ASSET_{i}"] = PositionInfo(
                symbol=f"ASSET_{i}", side=1, size=0.01, entry_price=100.0,
                current_price=100.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
                duration_hours=0.0, confidence=0.75,
            )
        ok, reason = risk_manager.can_open_position(
            "NEW_ASSET", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "maximum positions" in reason.lower()

    def test_rejects_oversized_position(self, risk_manager):
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, risk_manager.max_position_size * 2, 0.75, datetime.now()
        )
        assert not ok
        assert "exceeds limit" in reason.lower()

    def test_rejects_low_confidence(self, risk_manager):
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.1, datetime.now()
        )
        assert not ok
        assert "confidence" in reason.lower()

    def test_rejects_when_consecutive_losses_limit(self, risk_manager):
        risk_manager.consecutive_losses = risk_manager.max_consecutive_losses
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "consecutive losses" in reason.lower()

    def test_rejects_when_daily_drawdown_limit(self, risk_manager):
        risk_manager.daily_pnl = -(risk_manager.daily_drawdown_limit * risk_manager.portfolio_value + 1)
        ok, reason = risk_manager.can_open_position(
            "BTCUSDT", 1, 0.01, 0.75, datetime.now()
        )
        assert not ok
        assert "drawdown" in reason.lower()


class TestShouldClosePosition:
    def test_no_position_returns_false(self, risk_manager):
        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 50000.0, datetime.now()
        )
        assert not should
        assert "No position" in reason

    def test_emergency_stop_forces_close(self, risk_manager):
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75,
        )
        risk_manager.positions["BTCUSDT"] = pos
        risk_manager._trigger_emergency_stop("test_stop")

        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 50000.0, datetime.now()
        )
        assert should
        assert "emergency" in reason.lower()

    def test_stop_loss_triggers_close(self, risk_manager):
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75,
        )
        risk_manager.positions["BTCUSDT"] = pos
        # Preço caiu 5% → deve disparar stop loss de 2%
        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 47500.0, datetime.now()
        )
        assert should
        assert "stop loss" in reason.lower()

    def test_profit_target_triggers_close(self, risk_manager):
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75,
        )
        risk_manager.positions["BTCUSDT"] = pos
        # Preço subiu 6% → deve disparar profit target de 4%
        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 53000.0, datetime.now()
        )
        assert should
        assert "profit target" in reason.lower()

    def test_time_based_exit(self, risk_manager):
        old_time = datetime.now() - timedelta(hours=10)
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50100.0, unrealized_pnl=10.0, unrealized_pnl_pct=0.002,
            duration_hours=0.0, confidence=0.75, entry_time=old_time,
        )
        risk_manager.positions["BTCUSDT"] = pos
        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 50100.0, datetime.now()
        )
        assert should
        assert "holding period" in reason.lower()

    def test_normal_position_not_closed(self, risk_manager):
        recent_time = datetime.now() - timedelta(minutes=5)
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75, entry_time=recent_time,
        )
        risk_manager.positions["BTCUSDT"] = pos
        should, reason = risk_manager.should_close_position(
            "BTCUSDT", 50100.0, datetime.now()
        )
        assert not should, f"Posição normal não devia fechar: {reason}"


class TestRecordTradeResult:
    def test_win_resets_consecutive_losses(self, risk_manager):
        risk_manager.consecutive_losses = 3
        risk_manager.record_trade_result("BTCUSDT", 100.0, datetime.now())
        assert risk_manager.consecutive_losses == 0

    def test_loss_increments_consecutive_losses(self, risk_manager):
        risk_manager.record_trade_result("BTCUSDT", -200.0, datetime.now())
        assert risk_manager.consecutive_losses == 1

    def test_removes_position_after_close(self, risk_manager):
        pos = PositionInfo(
            symbol="BTCUSDT", side=1, size=0.1, entry_price=50000.0,
            current_price=50000.0, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
            duration_hours=0.0, confidence=0.75,
        )
        risk_manager.positions["BTCUSDT"] = pos
        risk_manager.record_trade_result("BTCUSDT", 50.0, datetime.now())
        assert "BTCUSDT" not in risk_manager.positions

    def test_daily_trades_incremented(self, risk_manager):
        before = risk_manager.daily_trades
        risk_manager.record_trade_result("BTCUSDT", 10.0, datetime.now())
        assert risk_manager.daily_trades == before + 1


class TestPositionSizing:
    def test_higher_confidence_larger_size(self, risk_manager):
        low_conf = risk_manager.calculate_position_size("BTCUSDT", 0.01, 0.02, 50000.0)
        high_conf = risk_manager.calculate_position_size("BTCUSDT", 0.02, 0.02, 50000.0)
        assert high_conf > low_conf, (
            f"Maior confiança deve dar size maior: low={low_conf:.6f} high={high_conf:.6f}"
        )

    def test_higher_volatility_smaller_size(self, risk_manager):
        low_vol = risk_manager.calculate_position_size("BTCUSDT", 0.01, 0.01, 50000.0)
        high_vol = risk_manager.calculate_position_size("BTCUSDT", 0.01, 0.50, 50000.0)
        assert high_vol < low_vol, (
            f"Maior volatilidade deve dar size menor: low_vol={low_vol:.6f} high_vol={high_vol:.6f}"
        )

    def test_size_within_limits(self, risk_manager):
        size = risk_manager.calculate_position_size("BTCUSDT", 0.9, 0.01, 50000.0)
        assert size <= risk_manager.max_position_size
        assert size >= 0.001


class TestRiskMultiplierAdjustment:
    def test_win_increases_multiplier(self, risk_manager):
        risk_manager.risk_multiplier = 1.0
        risk_manager._adjust_risk_multiplier(100.0)
        assert risk_manager.risk_multiplier > 1.0

    def test_loss_decreases_multiplier(self, risk_manager):
        risk_manager.risk_multiplier = 1.0
        risk_manager._adjust_risk_multiplier(-100.0)
        assert risk_manager.risk_multiplier < 1.0

    def test_multiplier_bounded_above(self, risk_manager):
        risk_manager.risk_multiplier = 2.0
        risk_manager._adjust_risk_multiplier(100.0)
        assert risk_manager.risk_multiplier <= 2.0

    def test_multiplier_bounded_below(self, risk_manager):
        risk_manager.risk_multiplier = 0.1
        risk_manager._adjust_risk_multiplier(-100.0)
        assert risk_manager.risk_multiplier >= 0.1


class TestEmergencyStop:
    def test_trigger_sets_flags(self, risk_manager):
        risk_manager._trigger_emergency_stop("drawdown excessivo")
        assert risk_manager.emergency_stop is True
        assert risk_manager.emergency_reason == "drawdown excessivo"

    def test_reset_clears_state(self, risk_manager):
        risk_manager._trigger_emergency_stop("teste")
        risk_manager.reset_emergency_stop("manual")
        assert risk_manager.emergency_stop is False
        assert risk_manager.emergency_reason is None
        assert risk_manager.consecutive_losses == 0
        assert risk_manager.risk_multiplier == 1.0
        assert risk_manager.cooldown_until is None


class TestGetRiskStatus:
    def test_returns_dict_with_required_keys(self, risk_manager):
        status = risk_manager.get_risk_status()
        required = [
            "emergency_stop", "risk_multiplier", "consecutive_losses",
            "daily_pnl", "active_positions", "portfolio_value", "limits",
        ]
        for key in required:
            assert key in status, f"Key '{key}' em falta no status"

    def test_limits_are_positive(self, risk_manager):
        status = risk_manager.get_risk_status()
        limits = status["limits"]
        for key, val in limits.items():
            assert val > 0, f"Limit '{key}' deve ser positivo: {val}"
