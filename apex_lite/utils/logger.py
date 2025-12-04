"""Logging setup for APEX-Lite"""

import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, 'extra_data'):
            log_entry.update(record.extra_data)
        
        return json.dumps(log_entry, ensure_ascii=False)


class StructuredLogger:
    """Wrapper for structured logging with extra context"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def _log_with_extra(self, level: int, message: str, extra_data: Optional[Dict[str, Any]] = None):
        """Log message with extra structured data"""
        if extra_data:
            # Create a new LogRecord with extra data
            record = self.logger.makeRecord(
                self.logger.name, level, "", 0, message, (), None
            )
            record.extra_data = extra_data
            self.logger.handle(record)
        else:
            self.logger.log(level, message)
    
    def info(self, message: str, **kwargs):
        """Log info message with optional extra data"""
        self._log_with_extra(logging.INFO, message, kwargs if kwargs else None)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with optional extra data"""
        self._log_with_extra(logging.WARNING, message, kwargs if kwargs else None)
    
    def error(self, message: str, **kwargs):
        """Log error message with optional extra data"""
        self._log_with_extra(logging.ERROR, message, kwargs if kwargs else None)
    
    def debug(self, message: str, **kwargs):
        """Log debug message with optional extra data"""
        self._log_with_extra(logging.DEBUG, message, kwargs if kwargs else None)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with optional extra data"""
        self._log_with_extra(logging.CRITICAL, message, kwargs if kwargs else None)
    
    # Trading-specific logging methods
    def log_signal(self, symbol: str, signal_type: str, confidence: float, 
                   features_hash: str, **kwargs):
        """Log trading signal generation"""
        self.info(
            f"Signal generated: {signal_type} for {symbol}",
            symbol=symbol,
            signal_type=signal_type,
            confidence=confidence,
            features_hash=features_hash,
            **kwargs
        )
    
    def log_trade(self, symbol: str, side: str, size: float, price: float, 
                  trade_id: str, **kwargs):
        """Log trade execution"""
        self.info(
            f"Trade executed: {side} {size} {symbol} @ {price}",
            symbol=symbol,
            side=side,
            size=size,
            price=price,
            trade_id=trade_id,
            **kwargs
        )
    
    def log_risk_event(self, event_type: str, symbol: str, details: Dict[str, Any]):
        """Log risk management events"""
        self.warning(
            f"Risk event: {event_type} for {symbol}",
            event_type=event_type,
            symbol=symbol,
            **details
        )
    
    def log_performance(self, symbol: str, pnl: float, sharpe: float, 
                       drawdown: float, **kwargs):
        """Log performance metrics"""
        self.info(
            f"Performance update for {symbol}",
            symbol=symbol,
            pnl=pnl,
            sharpe=sharpe,
            drawdown=drawdown,
            **kwargs
        )
    
    def log_latency(self, operation: str, latency_ms: float, **kwargs):
        """Log latency measurements"""
        level = logging.WARNING if latency_ms > 300 else logging.INFO
        self._log_with_extra(
            level,
            f"Latency: {operation} took {latency_ms:.1f}ms",
            {"operation": operation, "latency_ms": latency_ms, **kwargs}
        )


def setup_logger(name: str = "apex_lite", 
                 level: str = "INFO",
                 log_file: Optional[str] = None,
                 max_size_mb: int = 100,
                 backup_count: int = 5,
                 format_type: str = "json") -> StructuredLogger:
    """Setup structured logger for APEX-Lite
    
    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (optional)
        max_size_mb: Maximum log file size in MB
        backup_count: Number of backup files to keep
        format_type: Format type ('json' or 'text')
    
    Returns:
        StructuredLogger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Choose formatter
    if format_type == "json":
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_size_mb * 1024 * 1024,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return StructuredLogger(logger)


# Global logger instance
_global_logger: Optional[StructuredLogger] = None


def get_logger() -> StructuredLogger:
    """Get global logger instance"""
    global _global_logger
    if _global_logger is None:
        _global_logger = setup_logger()
    return _global_logger


def configure_logger_from_config(config_dict: Dict[str, Any]) -> StructuredLogger:
    """Configure logger from config dictionary"""
    global _global_logger
    
    _global_logger = setup_logger(
        level=config_dict.get('level', 'INFO'),
        log_file=config_dict.get('file'),
        max_size_mb=config_dict.get('max_size_mb', 100),
        backup_count=config_dict.get('backup_count', 5),
        format_type=config_dict.get('format', 'json')
    )
    
    return _global_logger