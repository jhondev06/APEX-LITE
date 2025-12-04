"""Kill switch system for emergency stops in APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import threading
import time

from ..utils import setup_logger, Config


class TriggerType(Enum):
    """Types of kill switch triggers"""
    DRAWDOWN = "drawdown"
    CONSECUTIVE_LOSSES = "consecutive_losses"
    DAILY_LOSS = "daily_loss"
    VOLATILITY_SPIKE = "volatility_spike"
    CORRELATION_BREAKDOWN = "correlation_breakdown"
    MANUAL = "manual"
    SYSTEM_ERROR = "system_error"
    MARKET_HALT = "market_halt"
    CONNECTION_LOSS = "connection_loss"
    RISK_LIMIT = "risk_limit"


class SeverityLevel(Enum):
    """Severity levels for kill switch activation"""
    WARNING = "warning"  # Monitor only
    SOFT_STOP = "soft_stop"  # Stop new positions
    HARD_STOP = "hard_stop"  # Close all positions
    EMERGENCY = "emergency"  # Immediate shutdown


@dataclass
class KillSwitchTrigger:
    """Kill switch trigger configuration"""
    trigger_type: TriggerType
    severity: SeverityLevel
    threshold: float
    lookback_period: Optional[timedelta]
    description: str
    enabled: bool = True
    cooldown_minutes: int = 30
    auto_reset: bool = False


@dataclass
class KillSwitchEvent:
    """Kill switch activation event"""
    timestamp: datetime
    trigger_type: TriggerType
    severity: SeverityLevel
    description: str
    current_value: float
    threshold: float
    auto_triggered: bool
    metadata: Dict[str, Any]
    resolved: bool = False
    resolved_timestamp: Optional[datetime] = None
    resolution_reason: Optional[str] = None


class KillSwitch:
    """Emergency kill switch system for trading operations"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(f"{__name__}.KillSwitch")
        
        # Kill switch state
        self.is_active = False
        self.current_severity = None
        self.activation_time = None
        self.activation_reason = None
        
        # Event tracking
        self.events: List[KillSwitchEvent] = []
        self.last_trigger_times: Dict[TriggerType, datetime] = {}
        
        # Monitoring state
        self.portfolio_value = 100000.0
        self.daily_pnl = 0.0
        self.peak_portfolio_value = 100000.0
        self.consecutive_losses = 0
        self.current_volatility = 0.0
        self.system_health_score = 1.0
        
        # Callbacks for actions
        self.callbacks: Dict[SeverityLevel, List[Callable]] = {
            SeverityLevel.WARNING: [],
            SeverityLevel.SOFT_STOP: [],
            SeverityLevel.HARD_STOP: [],
            SeverityLevel.EMERGENCY: []
        }
        
        # Initialize triggers
        self.triggers = self._initialize_triggers()
        
        # Monitoring thread
        self.monitoring_active = False
        self.monitoring_thread = None
        
        # Manual override
        self.manual_override = False
        self.override_reason = None
    
    def _initialize_triggers(self) -> List[KillSwitchTrigger]:
        """Initialize kill switch triggers from config
        
        Returns:
            List of configured triggers
        """
        triggers = []
        
        # Drawdown triggers
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.DRAWDOWN,
            severity=SeverityLevel.WARNING,
            threshold=0.05,  # 5% drawdown warning
            lookback_period=None,
            description="Portfolio drawdown warning at 5%",
            cooldown_minutes=15
        ))
        
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.DRAWDOWN,
            severity=SeverityLevel.SOFT_STOP,
            threshold=0.08,  # 8% drawdown soft stop
            lookback_period=None,
            description="Portfolio drawdown soft stop at 8%",
            cooldown_minutes=30
        ))
        
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.DRAWDOWN,
            severity=SeverityLevel.HARD_STOP,
            threshold=0.12,  # 12% drawdown hard stop
            lookback_period=None,
            description="Portfolio drawdown hard stop at 12%",
            cooldown_minutes=60
        ))
        
        # Daily loss triggers
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.DAILY_LOSS,
            severity=SeverityLevel.SOFT_STOP,
            threshold=0.03,  # 3% daily loss
            lookback_period=timedelta(days=1),
            description="Daily loss limit reached at 3%",
            cooldown_minutes=60
        ))
        
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.DAILY_LOSS,
            severity=SeverityLevel.HARD_STOP,
            threshold=0.05,  # 5% daily loss
            lookback_period=timedelta(days=1),
            description="Daily loss hard stop at 5%",
            cooldown_minutes=120
        ))
        
        # Consecutive losses
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.CONSECUTIVE_LOSSES,
            severity=SeverityLevel.WARNING,
            threshold=5,  # 5 consecutive losses
            lookback_period=None,
            description="5 consecutive losses warning",
            cooldown_minutes=30
        ))
        
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.CONSECUTIVE_LOSSES,
            severity=SeverityLevel.SOFT_STOP,
            threshold=8,  # 8 consecutive losses
            lookback_period=None,
            description="8 consecutive losses soft stop",
            cooldown_minutes=60
        ))
        
        # Volatility spike
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.VOLATILITY_SPIKE,
            severity=SeverityLevel.WARNING,
            threshold=3.0,  # 3x normal volatility
            lookback_period=timedelta(hours=1),
            description="Volatility spike warning at 3x normal",
            cooldown_minutes=15
        ))
        
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.VOLATILITY_SPIKE,
            severity=SeverityLevel.SOFT_STOP,
            threshold=5.0,  # 5x normal volatility
            lookback_period=timedelta(hours=1),
            description="Volatility spike soft stop at 5x normal",
            cooldown_minutes=30
        ))
        
        # System health
        triggers.append(KillSwitchTrigger(
            trigger_type=TriggerType.SYSTEM_ERROR,
            severity=SeverityLevel.EMERGENCY,
            threshold=0.5,  # System health below 50%
            lookback_period=None,
            description="Critical system health degradation",
            cooldown_minutes=5,
            auto_reset=False
        ))
        
        return triggers
    
    def update_portfolio_state(self, portfolio_value: float, daily_pnl: float, 
                             consecutive_losses: int, volatility: float):
        """Update portfolio state for monitoring
        
        Args:
            portfolio_value: Current portfolio value
            daily_pnl: Today's PnL
            consecutive_losses: Number of consecutive losses
            volatility: Current volatility measure
        """
        self.portfolio_value = portfolio_value
        self.daily_pnl = daily_pnl
        self.consecutive_losses = consecutive_losses
        self.current_volatility = volatility
        
        # Update peak value for drawdown calculation
        if portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = portfolio_value
        
        # Check triggers if not manually overridden
        if not self.manual_override:
            self._check_triggers()
    
    def update_system_health(self, health_score: float, metadata: Dict[str, Any] = None):
        """Update system health score
        
        Args:
            health_score: Health score between 0 and 1
            metadata: Additional health information
        """
        self.system_health_score = max(0.0, min(1.0, health_score))
        
        # Check system health triggers
        if not self.manual_override:
            self._check_system_health_triggers(metadata or {})
    
    def _check_triggers(self):
        """Check all enabled triggers for activation"""
        current_time = datetime.now()
        
        for trigger in self.triggers:
            if not trigger.enabled:
                continue
            
            # Check cooldown
            if trigger.trigger_type in self.last_trigger_times:
                last_trigger = self.last_trigger_times[trigger.trigger_type]
                cooldown_end = last_trigger + timedelta(minutes=trigger.cooldown_minutes)
                if current_time < cooldown_end:
                    continue
            
            # Check trigger condition
            should_trigger, current_value = self._evaluate_trigger(trigger)
            
            if should_trigger:
                self._activate_trigger(trigger, current_value, current_time)
    
    def _evaluate_trigger(self, trigger: KillSwitchTrigger) -> Tuple[bool, float]:
        """Evaluate if a trigger should activate
        
        Args:
            trigger: Trigger to evaluate
        
        Returns:
            Tuple of (should_trigger, current_value)
        """
        if trigger.trigger_type == TriggerType.DRAWDOWN:
            drawdown = (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value
            return drawdown >= trigger.threshold, drawdown
        
        elif trigger.trigger_type == TriggerType.DAILY_LOSS:
            daily_loss_pct = abs(self.daily_pnl) / self.portfolio_value if self.daily_pnl < 0 else 0
            return daily_loss_pct >= trigger.threshold, daily_loss_pct
        
        elif trigger.trigger_type == TriggerType.CONSECUTIVE_LOSSES:
            return self.consecutive_losses >= trigger.threshold, self.consecutive_losses
        
        elif trigger.trigger_type == TriggerType.VOLATILITY_SPIKE:
            # Assuming normal volatility is around 0.15 (15%)
            normal_volatility = 0.15
            volatility_multiple = self.current_volatility / normal_volatility
            return volatility_multiple >= trigger.threshold, volatility_multiple
        
        return False, 0.0
    
    def _check_system_health_triggers(self, metadata: Dict[str, Any]):
        """Check system health specific triggers
        
        Args:
            metadata: System health metadata
        """
        for trigger in self.triggers:
            if trigger.trigger_type != TriggerType.SYSTEM_ERROR or not trigger.enabled:
                continue
            
            if self.system_health_score <= trigger.threshold:
                self._activate_trigger(trigger, self.system_health_score, datetime.now(), metadata)
    
    def _activate_trigger(self, trigger: KillSwitchTrigger, current_value: float, 
                        timestamp: datetime, metadata: Dict[str, Any] = None):
        """Activate a kill switch trigger
        
        Args:
            trigger: Triggered kill switch
            current_value: Current value that triggered
            timestamp: Trigger timestamp
            metadata: Additional trigger metadata
        """
        # Create event
        event = KillSwitchEvent(
            timestamp=timestamp,
            trigger_type=trigger.trigger_type,
            severity=trigger.severity,
            description=trigger.description,
            current_value=current_value,
            threshold=trigger.threshold,
            auto_triggered=True,
            metadata=metadata or {}
        )
        
        self.events.append(event)
        self.last_trigger_times[trigger.trigger_type] = timestamp
        
        # Activate kill switch if not already active or if higher severity
        if not self.is_active or trigger.severity.value > self.current_severity.value:
            self._activate_kill_switch(trigger.severity, trigger.description, timestamp)
        
        # Execute callbacks
        self._execute_callbacks(trigger.severity, event)
        
        self.logger.critical(f"Kill switch triggered: {trigger.description} (value: {current_value:.4f}, threshold: {trigger.threshold:.4f})")
    
    def _activate_kill_switch(self, severity: SeverityLevel, reason: str, timestamp: datetime):
        """Activate the kill switch
        
        Args:
            severity: Severity level
            reason: Activation reason
            timestamp: Activation timestamp
        """
        self.is_active = True
        self.current_severity = severity
        self.activation_time = timestamp
        self.activation_reason = reason
        
        self.logger.critical(f"KILL SWITCH ACTIVATED - Severity: {severity.value}, Reason: {reason}")
    
    def _execute_callbacks(self, severity: SeverityLevel, event: KillSwitchEvent):
        """Execute registered callbacks for the severity level
        
        Args:
            severity: Severity level
            event: Kill switch event
        """
        for callback in self.callbacks.get(severity, []):
            try:
                callback(event)
            except Exception as e:
                self.logger.error(f"Error executing kill switch callback: {e}")
    
    def manual_trigger(self, severity: SeverityLevel, reason: str, 
                      metadata: Dict[str, Any] = None) -> bool:
        """Manually trigger kill switch
        
        Args:
            severity: Severity level
            reason: Reason for manual trigger
            metadata: Additional metadata
        
        Returns:
            True if successfully triggered
        """
        timestamp = datetime.now()
        
        # Create manual event
        event = KillSwitchEvent(
            timestamp=timestamp,
            trigger_type=TriggerType.MANUAL,
            severity=severity,
            description=f"Manual trigger: {reason}",
            current_value=0.0,
            threshold=0.0,
            auto_triggered=False,
            metadata=metadata or {}
        )
        
        self.events.append(event)
        
        # Activate kill switch
        self._activate_kill_switch(severity, f"Manual: {reason}", timestamp)
        
        # Execute callbacks
        self._execute_callbacks(severity, event)
        
        self.logger.warning(f"Kill switch manually triggered: {reason}")
        
        return True
    
    def reset(self, reason: str = "Manual reset", force: bool = False) -> bool:
        """Reset kill switch
        
        Args:
            reason: Reset reason
            force: Force reset even if conditions haven't improved
        
        Returns:
            True if successfully reset
        """
        if not self.is_active:
            self.logger.info("Kill switch is not active")
            return True
        
        # Check if conditions have improved (unless forced)
        if not force and not self._conditions_improved():
            self.logger.warning("Cannot reset kill switch: conditions have not improved")
            return False
        
        # Reset state
        self.is_active = False
        self.current_severity = None
        self.activation_time = None
        self.activation_reason = None
        self.manual_override = False
        self.override_reason = None
        
        # Mark recent events as resolved
        current_time = datetime.now()
        for event in self.events:
            if not event.resolved and (current_time - event.timestamp).total_seconds() < 3600:  # Last hour
                event.resolved = True
                event.resolved_timestamp = current_time
                event.resolution_reason = reason
        
        self.logger.info(f"Kill switch reset: {reason}")
        
        return True
    
    def _conditions_improved(self) -> bool:
        """Check if conditions have improved enough to allow reset
        
        Returns:
            True if conditions have improved
        """
        # Simple check: drawdown should be reduced
        current_drawdown = (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value
        
        # Allow reset if drawdown is below 50% of hard stop threshold
        if current_drawdown < 0.06:  # 6% (half of 12% hard stop)
            return True
        
        # Allow reset if system health is good
        if self.system_health_score > 0.8:
            return True
        
        return False
    
    def set_manual_override(self, enabled: bool, reason: str = None):
        """Set manual override to disable automatic triggers
        
        Args:
            enabled: Enable/disable override
            reason: Reason for override
        """
        self.manual_override = enabled
        self.override_reason = reason
        
        status = "enabled" if enabled else "disabled"
        self.logger.warning(f"Manual override {status}: {reason or 'No reason provided'}")
    
    def register_callback(self, severity: SeverityLevel, callback: Callable[[KillSwitchEvent], None]):
        """Register callback for kill switch events
        
        Args:
            severity: Severity level to register for
            callback: Callback function
        """
        if severity not in self.callbacks:
            self.callbacks[severity] = []
        
        self.callbacks[severity].append(callback)
        self.logger.info(f"Callback registered for {severity.value} events")
    
    def enable_trigger(self, trigger_type: TriggerType, enabled: bool = True):
        """Enable/disable specific trigger type
        
        Args:
            trigger_type: Type of trigger
            enabled: Enable/disable flag
        """
        for trigger in self.triggers:
            if trigger.trigger_type == trigger_type:
                trigger.enabled = enabled
        
        status = "enabled" if enabled else "disabled"
        self.logger.info(f"Trigger {trigger_type.value} {status}")
    
    def update_trigger_threshold(self, trigger_type: TriggerType, 
                               severity: SeverityLevel, new_threshold: float):
        """Update trigger threshold
        
        Args:
            trigger_type: Type of trigger
            severity: Severity level
            new_threshold: New threshold value
        """
        for trigger in self.triggers:
            if trigger.trigger_type == trigger_type and trigger.severity == severity:
                old_threshold = trigger.threshold
                trigger.threshold = new_threshold
                self.logger.info(f"Updated {trigger_type.value} {severity.value} threshold from {old_threshold} to {new_threshold}")
                break
    
    def start_monitoring(self, check_interval_seconds: int = 10):
        """Start background monitoring thread
        
        Args:
            check_interval_seconds: How often to check triggers
        """
        if self.monitoring_active:
            self.logger.warning("Monitoring already active")
            return
        
        self.monitoring_active = True
        
        def monitor():
            while self.monitoring_active:
                try:
                    if not self.manual_override:
                        self._check_triggers()
                    time.sleep(check_interval_seconds)
                except Exception as e:
                    self.logger.error(f"Error in monitoring thread: {e}")
                    time.sleep(check_interval_seconds)
        
        self.monitoring_thread = threading.Thread(target=monitor, daemon=True)
        self.monitoring_thread.start()
        
        self.logger.info(f"Kill switch monitoring started (interval: {check_interval_seconds}s)")
    
    def stop_monitoring(self):
        """Stop background monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
        
        self.logger.info("Kill switch monitoring stopped")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current kill switch status
        
        Returns:
            Status dictionary
        """
        recent_events = [e for e in self.events if (datetime.now() - e.timestamp).total_seconds() < 3600]
        
        status = {
            'is_active': self.is_active,
            'current_severity': self.current_severity.value if self.current_severity else None,
            'activation_time': self.activation_time.isoformat() if self.activation_time else None,
            'activation_reason': self.activation_reason,
            'manual_override': self.manual_override,
            'override_reason': self.override_reason,
            'monitoring_active': self.monitoring_active,
            'system_health_score': self.system_health_score,
            'portfolio_state': {
                'value': self.portfolio_value,
                'daily_pnl': self.daily_pnl,
                'peak_value': self.peak_portfolio_value,
                'current_drawdown': (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value,
                'consecutive_losses': self.consecutive_losses,
                'volatility': self.current_volatility
            },
            'recent_events': len(recent_events),
            'total_events': len(self.events),
            'enabled_triggers': sum(1 for t in self.triggers if t.enabled),
            'total_triggers': len(self.triggers)
        }
        
        return status
    
    def get_recent_events(self, hours: int = 24) -> List[KillSwitchEvent]:
        """Get recent kill switch events
        
        Args:
            hours: Number of hours to look back
        
        Returns:
            List of recent events
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [event for event in self.events if event.timestamp > cutoff_time]
    
    def export_events(self, start_time: datetime = None, 
                     end_time: datetime = None) -> pd.DataFrame:
        """Export events to DataFrame
        
        Args:
            start_time: Start time filter
            end_time: End time filter
        
        Returns:
            DataFrame of events
        """
        events_data = []
        
        for event in self.events:
            if start_time and event.timestamp < start_time:
                continue
            if end_time and event.timestamp > end_time:
                continue
            
            events_data.append({
                'timestamp': event.timestamp,
                'trigger_type': event.trigger_type.value,
                'severity': event.severity.value,
                'description': event.description,
                'current_value': event.current_value,
                'threshold': event.threshold,
                'auto_triggered': event.auto_triggered,
                'resolved': event.resolved,
                'resolved_timestamp': event.resolved_timestamp,
                'resolution_reason': event.resolution_reason
            })
        
        return pd.DataFrame(events_data)