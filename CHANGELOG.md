# Changelog

All notable changes to the APEX-Lite project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `CCXTBroker` implementation in `apex_lite/execution/crypto_broker.py` for connecting to Binance and other crypto exchanges natively on Linux.
- `CCXTDataLoader` in `apex_lite/ingest/ccxt_data_loader.py` for fetching live H4 candle data directly from the exchange (OHLCV format).
- `run_live_crypto.py` master script in `scripts/` to execute the trading loop natively without MT5.
- Crypto configuration block added to `config.yaml` for storing exchange API keys securely.

### Changed
- Removed `MetaTrader5` dependency from `requirements.txt` to fix compatibility issues on Linux systems.

### Removed
- Removed Windows-only MetaTrader 5 live execution path from the active crypto-focused workflow.

## [1.0.0] - 2025-12-28 (Original APEX-Lite H4)
### Added
- Original MT5 Breakout System architecture (LightGBM model, H4 timeframe).
- Data ingestion, technical feature pipeline, and backtesting simulation modules.
