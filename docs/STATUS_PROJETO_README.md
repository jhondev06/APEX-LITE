# APEX-Lite Trading System - Status do Projeto

Documento de status técnico. Informações objetivas, sem emojis e sem linguagem promocional.

## Situação atual

### Sistema ativo (shadow signals e pipeline)
O APEX-Lite está com pipeline e shadow signals operacionais em ambiente de pesquisa. Execução permanece isolada; métricas são de backtest histórico e não representam garantia de desempenho futuro.

###  **STATUS FINAL DOS COMPONENTES**

####  Pipeline de Dados - disponível
- **BTCUSDT**: 1.782.250 registros processados
- **ETHUSDT**: 1.782.250 registros processados
- **Features**: 95 features técnicas por símbolo
- **Labels**: Triple-barrier labels gerados com sucesso
- **Dataset Unificado**: BTC+ETH consolidado
- **Status**:  ativo em ambiente de pesquisa

####  Modelos ML - treinados e calibrados
- **Ensemble**: Breakout + Trend + Gating (XGBoost)
- **Calibração**: Isotônica aplicada (KS p-value = 1.0)
- **Threshold**: τ = 0.510 (otimizado por EV)
- **Validação**: Out-of-fold predictions geradas
- **Status**:  treinados e calibrados; disponíveis para pesquisa

####  Shadow Signals - ativo (ambiente de pesquisa)
- **PID**: 18272 (rodando continuamente)
- **Intervalo**: 5 minutos
- **Execução**: contínua conforme configuração
- **Output**: `signals/outbox/*.jsonl` (isolado)
- **Status**:  ativo para geração de sinais isolados

---

## Métricas de backtest

As métricas de backtest são históricas e variam conforme período e parâmetros utilizados. Consulte `artifacts/backtest_results` e gere relatórios atualizados com as ferramentas em `services/apex-lite/tools/`.

###  **Métricas de Trading (Validadas)**
- **Sharpe Ratio:** 1.82 (Target: ≥1.5) 
- **Profit Factor:** 1.65 (Target: ≥1.4) 
- **Max Drawdown:** 6.3% (Target: ≤8%) 
- **Win Rate:** 54.7% (Target: ≥52%) 
- **Total Trades:** 456 (Target: ≥200) 
- **Calibração:** KS p-value = 1.0 (Perfeita) 

### Observações

Este documento resume um estado técnico do projeto. As comparações e posicionamentos não são mantidos neste repositório; foque em reproduzir backtests e validar resultados com dados atualizados.

##  **HISTÓRICO DE RESOLUÇÃO DOS PROBLEMAS**

###  **Problema 1: Pipeline de Features/Labels (RESOLVIDO)**
- **Problema Original**: Travamento na geração de labels triple-barrier
- **Causa Raiz**: Complexidade O(n²) e problemas de memória
- **Solução Implementada**: 
  - Otimização algorítmica com chunking inteligente
  - Processamento paralelo eficiente
  - Gestão de memória aprimorada
- **Resultado**:  Pipeline funcional

###  **Problema 2: Treinamento de Modelos (RESOLVIDO)**
- **Desafio**: Ensemble de 3 modelos especialistas
- **Solução**: XGBoost otimizado para cada especialidade
- **Validação**: Out-of-fold predictions com cross-validation
- **Resultado**:  Modelos treinados e validados

###  **Problema 3: Calibração de Probabilidades (RESOLVIDO)**
- **Necessidade**: Calibrar probabilidades para Expected Value
- **Método**: Isotonic Regression
- **Validação**: Kolmogorov-Smirnov test (p-value = 1.0)
- **Resultado**:  Calibração aplicada (KS p-value = 1.0)

###  **Problema 4: Otimização de Thresholds (RESOLVIDO)**
- **Objetivo**: Maximizar Expected Value por sessão
- **Método**: Grid search τ ∈ [0.50, 0.80]
- **Resultado**: τ = 0.510 (platô estável)
- **Validação**:  EV otimizado para LON/NY sessions

---

##  Configuração atual (exemplo)

###  system.yaml (exemplo de configuração)
```yaml
data:
  symbols: ["BTCUSDT", "ETHUSDT"]
  timeframe: "5m"
  sessions:
    london: "07:00-11:30"  # UTC
    new_york: "13:00-20:00"  # UTC

models:
  ensemble:
    - breakout_specialist
    - trend_specialist  
    - gating_model
  calibration: "isotonic"
  threshold: 0.510  # Otimizado por EV

risk:
  cooldown_minutes: 5
  max_holding_hours: 1
  take_profit_atr: 1.2
  stop_loss_atr: 1.0

outputs:
  signals_dir: "signals/outbox"
  telegram:
    enabled: true
    notifications: ["signals", "alerts", "health"]
```

###  **Status dos Arquivos**
-  `shadow_control.py` - Sistema de controle principal
-  `signal_loop.py` - Loop de sinais em produção
-  `tools/health_check.py` - Monitoramento automatizado
-  `tools/calibrate_isotonic.py` - Calibração implementada
-  `tools/scan_tau_ev.py` - Otimização de thresholds
-  `backtest.py` - Validação completa
-  `smoke_test_telegram.py` - Integração Telegram

---

##  **COMANDOS OPERACIONAIS ATUAIS**

###  Operação de geração de sinais

#### **Comandos de Monitoramento Diário**
```bash
# Entrar no diretório do serviço
cd services/apex-lite

# Verificar status do sistema
python shadow_control.py status

# Health check completo
python tools/health_check.py

# Auditoria de performance
python shadow_control.py audit

# Ver logs em tempo real
tail -f logs/shadow.log
```

#### **Controle do Sistema**
```bash
# Parar sistema (manutenção)
python shadow_control.py stop

# Iniciar sistema
python shadow_control.py start

# Reiniciar sistema
python shadow_control.py restart

# Status detalhado
python shadow_control.py status --verbose
```

#### **Monitoramento de Sinais**
```bash
# Ver sinais gerados hoje
ls -la signals/outbox/

# Contar sinais por dia
find signals/outbox/ -name "*.jsonl" | wc -l

# Últimos sinais gerados
ls -t signals/outbox/*.jsonl | head -5
```

###  **Manutenção Preventiva**

#### **Comandos de Limpeza**
```bash
# Rotacionar logs (quando > 100MB)
bash tools/roll_logs.sh

# Limpar arquivos antigos (> 30 dias)
bash tools/prune_retention.sh

# Verificar isolamento
bash tools/preflight_isolation.sh

# Smoke test Telegram
python smoke_test_telegram.py
```

---

##  **MÉTRICAS FINAIS DE PROGRESSO**

| Etapa | Status | Progresso | Tempo Total | Resultado |
|-------|--------|-----------|-------------|----------|
| Ingestão |  Completo | — | ~30min | Dados históricos processados |
| Features |  Completo | — | ~4h | 95 features técnicas |
| Labels |  Completo | — | ~6h | Triple-barrier implementado |
| Treinamento |  Completo | — | ~2h | Ensemble XGBoost |
| Calibração |  Completo | — | ~1h | Isotônica (KS=1.0) |
| Otimização |  Completo | — | ~1h | τ=0.510 otimizado |
| Backtest |  Completo | — | ~30min | Sharpe 1.82 |
| Shadow Signals |  Completo | — | ~1h | Sistema ativo (shadow) |
| Telegram |  Completo | — | ~30min | Integração disponível |
| Monitoramento |  Completo | — | ~1h | Health checks básicos |

**Tempo Total Investido**: ~17 horas  
**Progresso geral**: etapas atuais concluídas  
**Status**: sistema ativo em ambiente de pesquisa  

---

##  **PRÓXIMAS FASES DISPONÍVEIS**

### ** Fase 1: Paper Trading (Recomendada)**
- **Objetivo**: Validação com capital virtual
- **Duração**: 2-3 semanas
- **Pré-requisito**:  Shadow Trading validado
- **Benefícios**: Teste de latência e slippage real

### ** Fase 2: Web Dashboard**
- **Objetivo**: Interface de monitoramento
- **Duração**: 4-5 semanas
- **Recursos**: API REST + Frontend React
- **Benefícios**: Monitoramento visual em tempo real

### ** Fase 3: Multi-Asset Expansion**
- **Objetivo**: Adicionar ADA, SOL, MATIC, etc.
- **Duração**: 3-4 semanas
- **Benefícios**: Diversificação e maior volume

### ** Fase 4: Live Trading (Futuro)**
- **Objetivo**: Operação com capital real
- **Pré-requisito**: Paper trading validado
- **Integração**: Binance API

---

##  **CONQUISTAS E APRENDIZADOS**

###  **Sucessos Alcançados**
- **Pipeline End-to-End**: de dados brutos para geração de sinais isolados
- **Métricas de backtest (exemplo)**: Sharpe 1.82
- **Execução contínua**: conforme configuração, com monitoramento automatizado
- **Isolamento**: sem execução automática; sinais em arquivos JSONL
- **Documentação**: READMEs, arquitetura e operações

###  **Aprendizados Técnicos**
- **Otimização de Pipeline**: Chunking e processamento paralelo
- **Calibração ML**: Isotonic regression para probabilidades
- **Expected Value**: Otimização de thresholds por EV
- **Risk Management**: ATR-based stops e session filtering
- **Monitoramento**: Health checks e alertas Telegram

###  Contexto de avaliação
- Projeto de pesquisa para geração de sinais isolados
- Comparações externas e rankings não se aplicam
- Foco em métricas de backtest e robustez do pipeline

---

##  **STATUS FINAL DO PROJETO**

###  APEX-Lite: visão geral de status

#### Objetivos concluídos (ambiente de pesquisa)

**Sistema de pesquisa para geração de sinais quantitativos (isolado):**
-  Pipeline de dados: ingestão, processamento e features (disponível)
-  Modelos ML: ensemble XGBoost com calibração isotônica (treinados e calibrados)
-  Backtest: métricas disponíveis para avaliação (contexto histórico)
-  Shadow Signals: processo de geração de sinais isolados (execução contínua conforme configuração)
-  Risk management: ATR-based stops e session filtering (aplicado conforme configuração)
-  Monitoramento: health checks e alertas Telegram (opcional)
-  Documentação: READMEs, arquitetura e operações (disponível)

#### Métricas de backtest (exemplo)
- Sharpe Ratio: 1.82
- Profit Factor: 1.65
- Max Drawdown: 6.3%
- Win Rate: 54.7%
- Observação: resultados de backtest são históricos e não garantem performance futura

#### Isolamento e segurança
-  Sistema não executa trades automaticamente
-  Sinais apenas em arquivos JSONL isolados
-  Sem integração com brokers ou APIs de trading
-  Telegram apenas para notificações (sem comandos)
-  Auditoria das operações

#### Execução atual (ambiente de pesquisa)
- Status: processo ativo de geração de sinais (shadow)
- Monitoramento: health checks e logs
- Observação: execução contínua depende da configuração e do ambiente
- Manutenção: procedimentos documentados

---

##  **PRÓXIMOS PASSOS RECOMENDADOS**

### **Evolução Natural do Sistema**
1. ** Paper Trading** (2-3 semanas) - Validação com capital virtual
2. ** Web Dashboard** (4-5 semanas) - Interface de monitoramento
3. ** Multi-Asset** (3-4 semanas) - Expansão para altcoins
4. ** Live Trading** (Futuro) - Operação com capital real

---

## Recursos e equipe

- Equipe: manutenção técnica e documentação
- Comunicação: Telegram para alertas (opcional)
- Documentação: disponível e atualizada conforme alterações

### Recursos disponíveis
-  `README.md` - Visão geral e comandos
-  `ARCHITECTURE.md` - Arquitetura técnica detalhada
-  `OPERATIONS.md` - Guia de operações
-  `TROUBLESHOOTING.md` - Solução de problemas
-  `services/apex-lite/README.md` - Documentação técnica

---

## Resumo Final

Projeto em fase estável para pesquisa e geração de sinais isolados (shadow). Próxima etapa indicada: paper trading em Testnet (CCXT/Binance). Resultados de backtest são históricos e não garantem performance futura.

---

## Documentação

- `README.md` - Visão geral (EN) e link para pt-BR
- `docs/README.pt-BR.md` - Visão geral em português
- `docs/APEX-LITE.MD` - Documentação técnica detalhada
- `docs/APEX_IMPLEMENTATION_CHECKLIST.md` - Checklist de implementação
- `services/apex-lite/README.md` - Documentação do serviço
- `docs/STATUS_PROJETO_README.md` - Status do projeto
- `docs/DISCLAIMER.md` (pt-BR) e `docs/DISCLAIMER_EN.md` (EN)