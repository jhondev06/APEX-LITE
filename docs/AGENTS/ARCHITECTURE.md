# APEX-Lite: Arquitetura Técnica



##  Visão Geral da Arquitetura

O APEX-Lite é um sistema de geração de sinais quantitativos, baseado em microserviços isolados, com pipeline de ML end-to-end e operação contínua em ambiente de pesquisa.

##  Diagrama de Arquitetura

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           APEX-Lite Trading System                             │
│              (Sistema de geração de sinais isolado)                           │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Layer    │    │   ML Pipeline   │    │  Shadow Signals │
│                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ Binance API │ │───▶│ │ Feature Eng │ │───▶│ │signal_loop  │ │
│ │ (Historical)│ │    │ │             │ │    │ │   (PID)     │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
│                 │    │        │        │    │        │        │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ Data Store  │ │    │ │ ML Models   │ │    │ │ JSONL Files │ │
│ │ (Processed) │ │    │ │ (Ensemble)  │ │    │ │ (Isolated)  │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Risk Manager   │    │   Calibration   │    │   Monitoring    │
│                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ ATR Stops   │ │    │ │ Isotonic    │ │    │ │ Health Check│ │
│ │ Cooldowns   │ │    │ │ Regression  │ │    │ │ (Automated) │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
│                 │    │        │        │    │        │        │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ Session     │ │    │ │ Threshold   │ │    │ │ Telegram    │ │
│ │ Filtering   │ │    │ │ Optimization│ │    │ │ Alerts      │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

##  Fluxo de Dados

### 1. Data Ingestion Pipeline
```
Binance API → Raw Data → Feature Engineering → Processed Dataset
     │              │              │                    │
     ▼              ▼              ▼                    ▼
  OHLCV         Parquet        Technical           Unified
  1-min         Files          Indicators          BTC+ETH
```

### 2. ML Training Pipeline
```
Processed Data → Model Training → Validation → Calibration → Production
      │               │              │            │             │
      ▼               ▼              ▼            ▼             ▼
  Features        Ensemble       Valid Preds   Isotonic    Optimized
  Labels        (3 Models)     (OOF)         Calib.      Thresholds
```

### 3. Shadow Signals Pipeline
```
Live Data → Feature Calc → Model Inference → Risk Filter → Signal Output
    │            │              │               │             │
    ▼            ▼              ▼               ▼             ▼
  5-min       Real-time      Probabilities   Session      JSONL
  Candles     Features       (Calibrated)    Filter       Files
```

##  Componentes Principais

### 1. Data Layer

#### Binance Data Ingestion
- **Localização:** `apex_lite/data/binance_client.py`
- **Função:** Download de dados históricos OHLCV
- **Assets:** BTCUSDT, ETHUSDT
- **Timeframe:** 1 minuto
- **Storage:** Parquet files em `data/raw/`

#### Feature Engineering
- **Localização:** `apex_lite/features/`
- **Componentes:**
  - `technical_indicators.py` - RSI, MACD, Bollinger, ATR
  - `price_features.py` - Returns, volatility, momentum
  - `market_structure.py` - Support/resistance, trends
- **Output:** Dataset unificado em `data/processed/`

### 2. ML Pipeline

#### Ensemble Models
- **Localização:** `apex_lite/models/`
- **Arquitetura:**
  ```
  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
  │ Breakout    │    │ Trend       │    │ Gating      │
  │ Specialist  │    │ Specialist  │    │ Model       │
  │ (XGBoost)   │    │ (XGBoost)   │    │ (XGBoost)   │
  └─────────────┘    └─────────────┘    └─────────────┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             ▼
                    ┌─────────────┐
                    │ Ensemble    │
                    │ Combiner    │
                    │ (Weighted)  │
                    └─────────────┘
  ```

#### Calibração Isotônica
- **Localização:** `services/apex-lite/tools/calibrate_isotonic.py`
- **Função:** Calibrar probabilidades para Expected Value
- **Método:** Isotonic Regression
- **Validação:** Kolmogorov-Smirnov test (KS p-value ≥ 0.05)
- **Output:** `models/apex_isotonic.joblib`

#### Threshold Optimization
- **Localização:** `services/apex-lite/tools/scan_tau_ev.py`
- **Método:** Grid search por Expected Value
- **Range:** τ ∈ [0.50, 0.80] com step 0.01
- **Critério:** Platô estável (ΔEV ≤ 3%)
- **Resultado:** τ = 0.510 (otimizado)

### 3. Shadow Signals System

#### Signal Loop
- Localização: `services/apex-lite/signal_loop.py`
- Status: processo ativo (PID: 18272)
- Intervalo: 5 minutos
- Operação: execução contínua conforme configuração
- Output: `signals/outbox/*.jsonl`

#### Control System
- **Localização:** `services/apex-lite/shadow_control.py`
- **Comandos:**
  - `status` - Verificar sistema
  - `start/stop/restart` - Controle de processo
  - `audit` - Auditoria de performance

### 4. Risk Management

#### Session Filtering
- **Londres:** 07:00-11:30 UTC
- **Nova York:** 13:00-20:00 UTC
- **Lógica:** Apenas sinais durante sessões ativas

#### Risk Guards
- **Cooldown:** 5 minutos entre trades
- **Time Stop:** 60 minutos máximo por posição
- **Take Profit:** 1.2x ATR
- **Stop Loss:** 1.0x ATR

### 5. Monitoring & Alerting

#### Health Check System
- **Localização:** `services/apex-lite/tools/health_check.py`
- **Verificações:**
  - Status do processo Shadow Signals
  - Integridade dos modelos
  - Disponibilidade de dados
  - Performance de latência
  - Espaço em disco

#### Telegram Integration
- **Bot Token:** Configurado via env vars
- **Notificações:**
  - Sinais gerados
  - Alertas de sistema
  - Métricas de performance
  - Status de health checks

##  Configurações

### System Configuration
- **Arquivo:** `services/apex-lite/configs/system.yaml`
- **Parâmetros:**
  - Assets e timeframes
  - Thresholds otimizados
  - Risk management rules
  - Output configurations

### Backtest Configuration
- **Arquivo:** `services/apex-lite/configs/backtest.yaml`
- **Parâmetros:**
  - Custos de transação (5 bps fees + 1 bp slippage)
  - Período de teste
  - Métricas de avaliação

##  Performance Metrics

### Métricas de Backtest (exemplo)
- Sharpe Ratio: 1.82
- Profit Factor: 1.65
- Max Drawdown: 6.3%
- Win Rate: 54.7%
- Total Trades: 456
- Calibração: KS p-value = 1.0

Observação: métricas de backtest são históricas e não garantem desempenho futuro.

### Alvos de avaliação
- Sharpe alvo: ≥ 1.5 
- Profit Factor alvo: ≥ 1.4 
- Drawdown máximo: ≤ 8% 
- Win Rate alvo: ≥ 52% 

##  Isolamento e Segurança

### Princípios de Isolamento
1. Sem execução automática: sistema apenas gera sinais
2. Arquivos JSONL: output isolado em `signals/outbox/`
3. Sem integração com broker: nenhuma conexão com APIs de trading
4. Telegram opcional: apenas notificações, sem comandos

### Auditoria e Compliance
- Logs completos: todas as operações registradas
- Versionamento: modelos e configurações versionados
- Backup: dados e modelos com backup automático
- Monitoramento: health checks contínuos

##  Escalabilidade

### Horizontal Scaling
- **Multi-Asset:** Adicionar novos pares facilmente
- **Multi-Timeframe:** Suporte a diferentes intervalos
- **Multi-Strategy:** Ensemble extensível

### Vertical Scaling
- **Hardware:** Otimizado para 8GB RAM + SSD
- **Latência:** < 10s para geração de sinais
- **Throughput:** Suporte a 100+ assets simultâneos

##  Roadmap Técnico

### Próximas Implementações
1. Paper Trading Engine - simulação com latência real
2. Web Dashboard - interface de monitoramento
3. API REST - integração externa
4. Multi-Asset Pipeline - expansão para altcoins
5. Advanced ML - Deep Learning e Reinforcement Learning

---

##  Status Arquitetural

**Arquitetura validada em ambiente de pesquisa**

- Modularidade: componentes independentes e testáveis
- Escalabilidade: preparado para crescimento
- Confiabilidade: monitoramento e observabilidade
- Performance: métricas de backtest documentadas
- Segurança: isolamento e auditoria de processos

APEX-Lite: arquitetura técnica para pesquisa em trading quantitativo.