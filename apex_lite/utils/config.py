"""Configuration management for APEX-Lite"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    symbols: List[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    timeframe: str = "1m"
    years_history: int = 5
    data_path: str = "./data"
    binance_vision_base_url: str = "https://data.binance.vision/data/spot/monthly/klines"
    # New parameters from config.yaml
    lookback_days: int = 365
    min_data_points: int = 1000
    download_missing: bool = True
    update_frequency: str = "daily"
    outlier_threshold: float = 3.0
    fill_method: str = "forward"
    resample_method: str = "last"
    binance_vision_url: str = "https://data.binance.vision"


@dataclass
class FeaturesConfig:
    lookback_periods: Dict[str, int] = field(default_factory=lambda: {
        "atr": 14, "vol_ewma": 20, "rsi": 14, "bb": 20, "hurst_window": 100
    })
    returns_periods: List[int] = field(default_factory=lambda: [1, 5, 15, 60])
    return_periods: List[int] = field(default_factory=lambda: [1, 5, 15, 60])
    whale_quantile: float = 0.99
    winsorize_limits: List[float] = field(default_factory=lambda: [0.01, 0.99])
    # New parameters from config.yaml
    volatility_windows: List[int] = field(default_factory=lambda: [10, 20, 50])
    momentum_periods: List[int] = field(default_factory=lambda: [5, 10, 20])
    enable_microstructure: bool = True
    enable_regime_detection: bool = True
    enable_volume_features: bool = True
    enable_time_features: bool = True
    max_features: int = 50
    # Compatibilidade com YAMLs que definem 'total_count' (alias para limite de features)
    total_count: int = 30
    # Categoria de features (do YAML raiz)
    categories: List[str] = field(default_factory=list)
    correlation_threshold: float = 0.95
    importance_threshold: float = 0.001


@dataclass
class LabelingConfig:
    horizon_minutes: int = 60
    horizon: int = 60  # Alias for horizon_minutes
    atr_target_multiplier: float = 1.2
    atr_stop_multiplier: float = 1.0
    embargo_minutes: int = 60
    # Additional required attributes
    profit_multiplier: float = 1.2  # Alias for atr_target_multiplier
    stop_multiplier: float = 1.0    # Alias for atr_stop_multiplier
    embargo_periods: int = 60        # Alias for embargo_minutes
    # New parameters from config.yaml
    method: str = "triple_barrier"
    profit_target: float = 0.02
    stop_loss: float = 0.01
    max_holding_period: int = 24
    enable_meta_labeling: bool = True
    meta_threshold: float = 0.55
    enable_sample_weights: bool = True
    weight_method: str = "time_decay"
    # Accept optional number of classes from YAML
    classes: Optional[int] = None


@dataclass
class ModelConfig:
    type: str = "lightgbm"
    params: Dict[str, Any] = field(default_factory=dict)
    threshold: float = 0.6


@dataclass
class RiskConfig:
    base_risk_pct: float = 0.15
    base_risk_per_trade: float = 0.01  # 1% per trade default
    max_daily_risk_pct: float = 1.0
    max_position_usd: float = 1000
    consecutive_losses_limit: int = 3
    daily_dd_limit_pct: float = 3.0
    cooldown_minutes: int = 5
    # New parameters from config.yaml
    max_position_size: float = 0.10
    max_total_exposure: float = 0.80
    max_correlation_exposure: float = 0.30
    max_daily_risk: float = 0.02
    max_daily_loss: float = 0.05
    max_daily_trades: int = 50
    max_consecutive_losses: int = 5
    max_drawdown: float = 0.15
    max_daily_drawdown: float = 0.05
    daily_drawdown_limit: float = 0.05  # Alias for max_daily_drawdown
    max_positions: int = 10
    max_positions_per_symbol: int = 1
    enable_dynamic_sizing: bool = True
    volatility_scaling: bool = True
    confidence_scaling: bool = True
    performance_scaling: bool = True


@dataclass
class CostsConfig:
    maker_fee: float = 0.0002
    taker_fee: float = 0.0004
    slippage_bp: int = 1
    slippage: float = 0.0005  # Add slippage attribute


@dataclass
class LiveConfig:
    websocket_url: str = "wss://stream.binance.com:9443/ws"
    feature_update_interval: int = 60
    signal_cooldown: int = 300
    max_latency_ms: int = 300


@dataclass
class ExecutionConfig:
    adapter: str = "paper"
    ccxt: Dict[str, Any] = field(default_factory=lambda: {
        "exchange": "binance", "api_key": None, "secret": None, "sandbox": True
    })
    # New parameters from config.yaml
    order_timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit: float = 0.1
    default_order_type: str = "market"
    default_time_in_force: str = "day"
    enable_partial_fills: bool = True
    max_slippage: float = 0.005
    enable_rate_limiting: bool = True
    max_orders_per_second: float = 5.0
    max_orders_per_minute: float = 100.0
    enable_order_validation: bool = True
    min_order_size: float = 10.0
    max_order_size: float = 100000.0
    commission_per_share: float = 0.005
    commission_minimum: float = 1.0
    margin_requirement: float = 0.10
    enable_margin_trading: bool = False
    supported_adapters: List[str] = field(default_factory=lambda: ["paper", "ccxt"])


@dataclass
class TelegramConfig:
    enabled: bool = True
    bot_token: Optional[str] = None
    chat_id: Optional[str] = None
    alerts: Dict[str, bool] = field(default_factory=lambda: {
        "new_signal": True, "trade_executed": True, 
        "risk_alert": True, "system_status": True
    })
    # New parameters from config.yaml
    enable: bool = False
    notify_trades: bool = True
    notify_signals: bool = False
    notify_errors: bool = True
    notify_performance: bool = True
    status_update_interval: int = 3600


@dataclass
class ModelsConfig:
    train_split: float = 0.7
    validation_split: float = 0.2
    test_split: float = 0.1
    min_training_samples: int = 5000
    min_samples_per_class: int = 100
    ensemble_method: str = "weighted_average"
    validation_metric: str = "f1_score"
    save_models: bool = True
    model_path: str = "models"
    retrain_frequency: str = "weekly"
    # Expert models
    breakout_expert: Dict[str, Any] = field(default_factory=lambda: {
        "enable": True, "squeeze_threshold": 0.1, "volatility_threshold": 0.02, "volume_threshold": 1.5
    })
    trend_expert: Dict[str, Any] = field(default_factory=lambda: {
        "enable": True, "trend_strength_threshold": 0.3, "momentum_threshold": 0.1, "regime_filter": True
    })
    
    # Add breakout and trend model configs with required attributes
    @property
    def breakout(self):
        return type('BreakoutConfig', (), {
            'threshold': 0.6,
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20,
            'lambda_l1': 0.0,
            'lambda_l2': 0.0
        })()
    
    @property
    def ensemble(self):
        """Configurações para o ensemble/gating system"""
        return type('EnsembleConfig', (), {
            'confidence_threshold': 0.6,
            'method': self.ensemble_method
        })()
    
    @property
    def trend(self):
        return type('TrendConfig', (), {
            'threshold': 0.6,
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20,
            'lambda_l1': 0.0,
            'lambda_l2': 0.0
        })()


@dataclass
class PositionSizingConfig:
    default_method: str = "fixed_risk"
    risk_per_trade: float = 0.01
    kelly_fraction: float = 0.25
    kelly_lookback: int = 100
    target_volatility: float = 0.15
    volatility_lookback: int = 20
    min_confidence: float = 0.55
    max_confidence_multiplier: float = 2.0
    correlation_adjustment: bool = True
    regime_adjustment: bool = True
    performance_adjustment: bool = True


@dataclass
class KillSwitchConfig:
    enable: bool = True
    max_drawdown_trigger: float = 0.10
    max_daily_loss_trigger: float = 0.03
    max_consecutive_losses: int = 8
    volatility_spike_threshold: float = 0.05
    enable_system_monitoring: bool = True
    max_system_errors: int = 10
    heartbeat_timeout: int = 300
    close_all_positions: bool = True
    cancel_all_orders: bool = True
    disable_new_trades: bool = True


@dataclass
class BrokerConfig:
    broker_name: str = "simulated"
    sandbox: bool = True
    api_key: str = ""
    api_secret: str = ""
    account_type: str = "margin"
    enable_market_data: bool = True
    market_data_symbols: List[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    simulated: Dict[str, Any] = field(default_factory=lambda: {
        "initial_balance": 100000.0, "fill_probability": 0.95, 
        "partial_fill_probability": 0.10, "slippage_std": 0.001
    })


@dataclass
class BacktestConfig:
    start_date: str = "2023-01-01"
    end_date: str = "2024-01-01"
    initial_capital: float = 100000.0
    commission: float = 0.001
    slippage: float = 0.0005
    position_size: float = 0.10
    stop_loss: float = 0.02
    take_profit: float = 0.04
    max_holding_period: int = 168
    benchmark_symbol: str = "BTCUSDT"
    risk_free_rate: float = 0.02
    save_trades: bool = True
    save_equity_curve: bool = True
    save_metrics: bool = True
    generate_report: bool = True


@dataclass
class MonitoringConfig:
    heartbeat_interval: float = 30.0
    save_state_interval: float = 300.0
    state_file: str = "data/system_state.json"
    track_performance: bool = True
    performance_update_interval: float = 60.0
    enable_alerts: bool = True
    alert_on_errors: bool = True
    alert_on_kills_switch: bool = True
    alert_on_large_drawdown: bool = True


@dataclass
class LoggingConfig:
    level: str = "INFO"
    console_output: bool = True
    file_output: bool = True
    log_directory: str = "logs"
    max_file_size: str = "10MB"
    backup_count: int = 5
    log_trades: bool = True
    log_signals: bool = True
    log_orders: bool = True
    log_positions: bool = True
    log_risk_events: bool = True
    log_market_data: bool = False


@dataclass
class ResearchConfig:
    analyze_features: bool = True
    feature_importance_plots: bool = True
    correlation_analysis: bool = True
    model_performance_plots: bool = True
    prediction_analysis: bool = True
    error_analysis: bool = True
    signal_analysis: bool = True
    trade_analysis: bool = True
    performance_attribution: bool = True
    save_plots: bool = True
    plot_directory: str = "plots"
    save_analysis: bool = True
    analysis_directory: str = "analysis"


class Config:
    """Central configuration manager for APEX-Lite"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config.yaml"
        self._load_config()
        self._load_env_vars()
    
    def _resolve_env_vars(self, data):
        """Recursively resolve ${ENV_VAR} and ${ENV_VAR:-default} patterns"""
        import re
        if isinstance(data, dict):
            return {k: self._resolve_env_vars(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._resolve_env_vars(item) for item in data]
        elif isinstance(data, str):
            def _replace(match):
                expr = match.group(1)
                if ':-' in expr:
                    var, default = expr.split(':-', 1)
                    return os.environ.get(var.strip(), default.strip())
                return os.environ.get(expr.strip(), '')
            return re.sub(r'\$\{([^}]+)\}', _replace, data)
        return data

    def _load_config(self):
        """Load configuration from YAML file"""
        config_file = Path(self.config_path)

        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(config_file, 'r', encoding='utf-8') as f:
            raw_data = yaml.safe_load(f) or {}

        config_data = self._resolve_env_vars(raw_data)
        
        # Initialize configuration sections
        self.data = DataConfig(**config_data.get('data', {}))
        
        # Features with alias handling for total_count -> max_features
        features_raw = (config_data.get('features', {}) or {})
        self.features = FeaturesConfig(**features_raw)
        # Sincronizar alias: se YAML fornece total_count mas não max_features, alinhar max_features
        if 'total_count' in features_raw and 'max_features' not in features_raw:
            try:
                self.features.max_features = int(self.features.total_count)
            except Exception:
                pass
        
        # Labeling: filter unknown keys to avoid TypeError from YAML extras
        _labeling_raw = (config_data.get('labeling', {}) or {})
        try:
            from dataclasses import fields as _dc_fields
            _allowed = {f.name for f in _dc_fields(LabelingConfig)}
            _labeling_kwargs = {k: v for k, v in _labeling_raw.items() if k in _allowed}
        except Exception:
            _labeling_kwargs = _labeling_raw
        self.labeling = LabelingConfig(**_labeling_kwargs)
        
        # Models configuration
        models_data = (config_data.get('models', {}) or {})
        # Filter unknown keys for ModelsConfig to avoid TypeError from extra YAML fields (e.g., 'artifacts_dir')
        try:
            from dataclasses import fields as _dc_fields
            _allowed_models = {f.name for f in _dc_fields(ModelsConfig)}
            _models_kwargs = {k: v for k, v in models_data.items() if k in _allowed_models}
        except Exception:
            _models_kwargs = models_data
        
        # Breakout/Trend specific model configs with filtering
        try:
            _allowed_modelcfg = {f.name for f in _dc_fields(ModelConfig)}
            _breakout_raw = (models_data.get('breakout', {}) or {})
            _trend_raw = (models_data.get('trend', {}) or {})
            _breakout_kwargs = {k: v for k, v in _breakout_raw.items() if k in _allowed_modelcfg}
            _trend_kwargs = {k: v for k, v in _trend_raw.items() if k in _allowed_modelcfg}
        except Exception:
            _breakout_kwargs = models_data.get('breakout', {}) or {}
            _trend_kwargs = models_data.get('trend', {}) or {}
        
        self.breakout_model = ModelConfig(**_breakout_kwargs)
        self.trend_model = ModelConfig(**_trend_kwargs)
        self.models = ModelsConfig(**_models_kwargs)
        
        # Other configurations
        self.gating = config_data.get('gating', {})

        # Helper to filter unknown keys for dataclass-based configs
        try:
            from dataclasses import fields as _dc_fields
            def _filter_cfg(_cls, _raw):
                try:
                    _allowed = {f.name for f in _dc_fields(_cls)}
                    return {k: v for k, v in ((_raw or {}).items()) if k in _allowed}
                except Exception:
                    return _raw or {}
        except Exception:
            def _filter_cfg(_cls, _raw):
                return _raw or {}

        self.risk = RiskConfig(**_filter_cfg(RiskConfig, config_data.get('risk', {})))
        self.costs = CostsConfig(**_filter_cfg(CostsConfig, config_data.get('costs', {})))
        self.backtest = BacktestConfig(**_filter_cfg(BacktestConfig, config_data.get('backtest', {})))
        self.live = LiveConfig(**_filter_cfg(LiveConfig, config_data.get('live', {})))
        self.execution = ExecutionConfig(**_filter_cfg(ExecutionConfig, config_data.get('execution', {})))
        self.telegram = TelegramConfig(**_filter_cfg(TelegramConfig, config_data.get('telegram', {})))
        self.logging = LoggingConfig(**_filter_cfg(LoggingConfig, config_data.get('logging', {})))
        # Optional research section
        try:
            self.research = ResearchConfig(**_filter_cfg(ResearchConfig, config_data.get('research', {})))
        except Exception:
            pass

    def _load_env_vars(self):
        """Load sensitive data from environment variables"""
        # Telegram credentials
        if not self.telegram.bot_token:
            self.telegram.bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
        if not self.telegram.chat_id:
            self.telegram.chat_id = os.getenv('TELEGRAM_CHAT_ID')

        # Validate/normalize execution adapter
        if getattr(self.execution, 'supported_adapters', None):
            if self.execution.adapter not in self.execution.supported_adapters:
                # Fallback seguro: usar 'paper' quando adapter não suportado
                self.execution.adapter = "paper"

        # CCXT credentials
        if not self.execution.ccxt['api_key']:
            self.execution.ccxt['api_key'] = os.getenv('BINANCE_API_KEY')
        if not self.execution.ccxt['secret']:
            self.execution.ccxt['secret'] = os.getenv('BINANCE_SECRET')
    
    def get_data_path(self, symbol: str, year: int, month: int) -> Path:
        """Get processed data path for symbol/year/month"""
        return Path(self.data.data_path) / "processed" / symbol / f"year={year}" / f"month={month:02d}"
    
    def get_raw_data_path(self, symbol: str) -> Path:
        """Get raw data path for symbol"""
        return Path(self.data.data_path) / "raw" / symbol
    
    def get_artifacts_path(self) -> Path:
        """Get artifacts directory path"""
        return Path("artifacts")
    
    def get_logs_path(self) -> Path:
        """Get logs directory path"""
        return Path("logs")
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of errors"""
        errors = []
        
        # Check required Telegram credentials if enabled
        if self.telegram.enabled:
            if not self.telegram.bot_token:
                errors.append("Telegram bot token is required when Telegram is enabled")
            if not self.telegram.chat_id:
                errors.append("Telegram chat ID is required when Telegram is enabled")
        
        # Check execution adapter credentials
        if getattr(self.execution, 'supported_adapters', None):
            if self.execution.adapter not in self.execution.supported_adapters:
                errors.append("Unsupported execution adapter. Use 'paper' or 'ccxt'.")
        
        if self.execution.adapter == "ccxt":
            if not all([self.execution.ccxt['api_key'], 
                       self.execution.ccxt['secret']]):
                errors.append("CCXT credentials (api_key, secret) are required")
        
        # Validate risk parameters
        if self.risk.base_risk_pct <= 0 or self.risk.base_risk_pct > 1:
            errors.append("base_risk_pct must be between 0 and 1")
        
        if self.risk.max_daily_risk_pct <= 0 or self.risk.max_daily_risk_pct > 1:
            errors.append("max_daily_risk_pct must be between 0 and 1")
        
        return errors
    
    def __repr__(self) -> str:
        return f"Config(symbols={self.data.symbols}, adapter={self.execution.adapter})"


def load_config(config_path: str = "config.yaml") -> Config:
    """Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Config object
    """
    return Config(config_path)