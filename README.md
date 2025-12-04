# APEX-Lite: Modular Quant Trading System

APEX-Lite is a compact, engineering-first quantitative trading project. It provides a reproducible pipeline for data ingestion, feature engineering, model training, calibration, backtesting, and isolated signal generation. Paper/testnet execution is optional via a CCXT adapter (Binance Testnet).

Key characteristics
- Modular ML ensemble (Breakout + Trend + Gate) with isotonic calibration
- Feature Contract (Schema) with alignment and verification before inference
- Backtesting and risk controls (position sizing, cooldowns, kill switch)
- Clean separation of signal generation and execution (paper/testnet only)
- Reproducible scripts, logs, and CI workflow

Languages & documentation
- English: this README
- Portuguese (pt-BR): docs/README.pt-BR.md
- Disclaimer: docs/DISCLAIMER.md (pt-BR) and docs/DISCLAIMER_EN.md (EN)

Status & positioning
- Research-oriented; results from backtests are historical and do not guarantee future performance
- Designed to complement modular neural laboratory (signals/experiments) and sentix (feature/sentiment inputs)

Quick start
1) Requirements: Python 3.10+
2) Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3) Run the pipeline (example):
   ```bash
   python scripts/run_apex_lite_pipeline.py
   ```
4) System tests:
   ```bash
   python scripts/test_system.py
   ```

Paper/testnet execution (optional)
- CCXT adapter planned for Binance Testnet
- Signals are generated in files under services/apex-lite/signals/outbox/ and can be executed in a sandbox flow
- Keep live/HFT execution separate; this project prioritizes isolation and research reproducibility

Repository structure (selected)
- apex_lite/: library modules (features, models, risk, backtest, execution)
- services/apex-lite/: operational scripts for signal generation and backtests
- docs/: extended documentation (guides, status reports, checklists)
- artifacts/: generated backtest results and trained model snapshots
- .github/workflows/ci.yml: minimal CI to run system tests on push/PR

Security & tokens
- Do not commit API keys or secrets. Use environment variables.
- See docs/SECURITY_GUIDE.md for basic guidelines.

License
- Apache License 2.0 (see LICENSE)

Disclaimer
- This repository is for educational/research use. It is not financial advice.
- Please read docs/DISCLAIMER_EN.md and docs/DISCLAIMER.md before using any component.