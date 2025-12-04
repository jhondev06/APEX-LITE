# APEX-Lite: Sistema de Trading Quantitativo

Projeto open-source com pipeline de dados, engenharia de features, treinamento de modelos e backtest. Documentação técnica objetiva, sem emojis e sem linguagem promocional.

**Sistema de trading quantitativo com ML ensemble, calibração isotônica e geração de sinais isolados.**

Nota: métricas de backtest estão disponíveis em `artifacts/backtest_results`. São métricas históricas e sujeitas a variação; não representam garantia de desempenho futuro.

---

## Status atual

### Execução atual (ambiente de pesquisa)
- Status: pipeline em execução (dados, features, modelos, backtest)
- Shadow signals: serviço de geração de sinais isolados (opcional)
- Telegram: integração opcional (desativada por padrão)
- Calibração: isotônica aplicada no conjunto de validação
- Thresholds: otimizados via análise de expected value por sessão

### Dados finais processados

#### BTCUSDT
- Features: 95
- Amostras: 30.246 labels válidos
- Período: 2021-08-12 a 2024-12-31
- Distribuição: Buy 37.7% | Hold 24.8% | Sell 37.5%
- Holding médio: 57.9 minutos
- Retorno médio: 0.002%

#### ETHUSDT
- Features: 95
- Amostras: 30.591 labels válidos
- Período: 2021-08-12 a 2024-12-31
- Distribuição: Buy 40.1% | Hold 20.3% | Sell 39.5%
- Holding médio: 57.3 minutos
- Retorno médio: 0.0007%

### Arquivos gerados
- `BTCUSDT_features.parquet` - 95 features técnicas
- `BTCUSDT_labels.parquet` - Labels triple-barrier
- `BTCUSDT_summary.json` - Estatísticas
- `ETHUSDT_features.parquet` - 95 features técnicas
- `ETHUSDT_labels.parquet` - Labels triple-barrier
- `ETHUSDT_summary.json` - Estatísticas

### Qualidade dos dados
- Total de amostras: 60.837 labels
- Distribuição: ~38-40% Buy, ~37-40% Sell, ~20-25% Hold
- Período médio de retenção: ~57 min
- Dados históricos: ~3.4 anos

### Operação (opcional)

#### Shadow Signals (isolado)
```bash
# Status do sistema
cd services/apex-lite
python shadow_control.py status

# Auditoria EV diária
python shadow_control.py audit

# Ver logs em tempo real
tail -f logs/shadow.log

# Health check completo
python tools/health_check.py
```

#### Telegram (opcional)
-  **Notificações:** Sinais em tempo real
-  **Retry automático:** Sistema resiliente
-  **Template:** ` APEX-Lite | {symbol} | {side} | p={p:.3f} | τ=0.510`
-  **Status:** Funcionando (HTTP 200)

#### Monitoramento
-  **Métricas:** EV por sessão (LON/NY)
-  **Isolamento:** Verificação automática
-  **Logs:** Rotação e retenção automática
-  **Alertas:** Telegram + arquivo JSONL

---

## Performance de backtest (exemplo)

### Métricas

Métricas de backtest estão disponíveis em `artifacts/backtest_results`. Para análise, utilize os scripts em `services/apex-lite/tools/` e gere resumos atualizados conforme o período e o conjunto de dados utilizados.

### Observações

Este repositório demonstra um pipeline completo de dados, features, treinamento e backtest. Resultados apresentados são referentes a backtests específicos e não constituem promessa de desempenho. Ajuste os parâmetros e gere seus próprios relatórios para avaliações atualizadas.

---

##  **COMO FUNCIONA (Explicação Simples)**

### 1. Triple-Barrier Labeling (explicação simplificada)
```
 Preço Atual: $50,000
 Meta de Lucro: $51,000 (+2%)
 Stop Loss: $49,500 (-1%)
Tempo limite: 60 minutos

 O que acontecer PRIMEIRO define o resultado:
    Bateu a meta? = COMPRA (label +1)
    Bateu o stop? = VENDA (label -1)
   Tempo esgotou? = NEUTRO (label 0)
```

### **2. Ensemble de Especialistas (3 IAs Trabalhando Juntas)**

####  **Especialista Breakout**
- **Foco**: Detecta rompimentos de consolidação
- **Sinais**: Squeeze + volume alto + momentum
- **Quando atua**: Mercado lateral → explosão de movimento

####  **Especialista Trend**
- **Foco**: Segue tendências estabelecidas
- **Sinais**: Momentum sustentado + regime favorável
- **Quando atua**: Tendência clara em qualquer direção

####  **Gate de Anomalia**
- **Foco**: Detecta condições anômalas
- **Função**: BLOQUEIA operações em momentos perigosos
- **Proteção**: Evita trades em crashes, manipulações, etc.

### **3. Decisão Final (Ensemble Inteligente)**
```python
# Exemplo de decisão:
breakout_score = 0.75  # 75% confiança
trend_score = 0.60     # 60% confiança
anomaly_flag = False   # Sem anomalia

# Pesos dinâmicos por regime:
if market_regime == "high_vol":
    breakout_weight = 0.7
    trend_weight = 0.3
else:
    breakout_weight = 0.4
    trend_weight = 0.6

# Decisão final:
final_score = (breakout_score * breakout_weight + 
               trend_score * trend_weight)

if final_score > 0.65 and not anomaly_flag:
    action = "BUY"
```

### 4. Execução (opcional/paper)
- **Position Sizing**: Tamanho baseado em confiança e volatilidade
- **Risk Management**: Stop automático em 3 perdas seguidas
- **Kill Switch**: Pausa total se drawdown > 8%
- **Rebalanceamento**: Pesos ajustados por performance recente

---

## Arquitetura Técnica

### Contrato de Features (Schema)

Para garantir compatibilidade entre treinamento e inferência, o projeto mantém um contrato de features:
- Persistência: nomes das features usadas no treinamento são salvos em `data/processed/*_feature_names.txt`.
- Alinhamento automático na inferência: scripts aplicam alinhamento antes de predizer (adiciona colunas faltantes com 0.0, remove extras e reordena conforme o schema).
  - Implementado em: `services/apex-lite/tools/make_valid_preds.py`, `services/apex-lite/generate_valid_preds.py`, `services/apex-lite/backtest.py`.
- Verificação de contrato:
  - `services/apex-lite/tools/health_check.py`: `check_feature_schema()` compara features geradas com o arquivo de nomes e reporta OK/NOK.
  - `scripts/test_system.py`: `test_feature_schema_contract()` integra a verificação ao teste de sistema.
- Atualização de schema:
  - Ao re-treinar com novo conjunto de features, salve os arquivos `*_feature_names.txt` e rode o health check e os testes.
  - Opcional: versionar o schema (hash/data) e exigir re-treino quando houver mudanças.

### **Pipeline de Dados**
```
 Binance Vision (5 anos, 1min) 
    ↓
 95 Features Técnicas
    ↓
 Triple-Barrier Labels
    ↓
 Treinamento de Especialistas
    ↓
 Ensemble Dinâmico
    ↓
 Geração de sinais (isolada)
```

### **Features Principais (95 total)**
- **Preço (29)**: Retornos, volatilidade, gaps, momentum
- **Técnicas (35)**: RSI, MACD, Bollinger, ATR, etc.
- **Volume (20)**: CVD, detecção de grandes participantes, fluxo agregado
- **Regime (11)**: Squeeze, tendência, sessões, correlações

### **Modelos de ML**
- **Breakout**: LightGBM otimizado para squeeze + momentum
- **Trend**: Ensemble (LightGBM + Linear) para direção
- **Anomaly**: IsolationForest + z-score para detecção

---

## Instalação e Operação

### **Pré-requisitos**
- Python 3.10+
- 8GB RAM
- SSD (recomendado)
- Telegram Bot Token (para notificações)

### **Instalação Rápida**
```bash
# 1. Clone o repositório (projeto privado)
git clone <private-repo-url>
cd APEX

# 2. Instale dependências
pip install -r requirements.txt

# 3. Configure Telegram (opcional)
export TELEGRAM_BOT_TOKEN="your-bot-token"
export TELEGRAM_CHAT_ID="your-chat-id"
```

### Execução atual (ambiente de pesquisa)
```bash
# Verificar status do sistema
cd services/apex-lite
python shadow_control.py status

# Ver sinais em tempo real
tail -f logs/shadow.log

# Auditoria de performance
python shadow_control.py audit

# Health check completo
python tools/health_check.py

# Parar/reiniciar sistema
python shadow_control.py stop
python shadow_control.py start
```

### **Comandos de Manutenção**
```bash
# Rotacionar logs
bash tools/roll_logs.sh

# Limpar arquivos antigos
bash tools/prune_retention.sh

# Verificar isolamento
bash tools/preflight_isolation.sh

# Smoke test Telegram
python smoke_test_telegram.py
```

---

##  **ESTRUTURA DO PROJETO**

### **Diretórios Principais**
```
APEX/
├── AGENTS/                      #  Documentação para LLMs
│   ├── LLM_GUIDELINES.md        # Manual anti-delírio (LEIA PRIMEIRO!)
│   ├── ARCHITECTURE.md          # Arquitetura técnica detalhada
│   ├── OPERATIONS.md            # Guia de operações
│   ├── TROUBLESHOOTING.md       # Soluções para problemas
│   ├── AGENTS.md                # Configurações de agentes AI
│   └── README.md                # Índice da documentação LLM
├── scripts/                     #  Scripts utilitários organizados
│   ├── create_valid_preds.py    # Geração de predições para teste
│   ├── debug_*.py               # Scripts de debug e diagnóstico
│   ├── process_features_*.py    # Variantes do processamento
│   ├── run_*.py                 # Scripts de execução principal
│   ├── train_models.py          # Treinamento de modelos ML
│   ├── test_system.py           # Testes do sistema completo
│   └── README.md                # Documentação dos scripts
├── services/apex-lite/          # Serviço de geração de sinais isolados
│   ├── configs/                 # Configurações (system.yaml, backtest.yaml)
│   ├── tools/                   # Ferramentas (health_check, shadow_eval)
│   ├── models/                  # Modelos treinados (.joblib)
│   ├── artifacts/               # Resultados (métricas, predições)
│   ├── signals/outbox/          # Sinais JSONL isolados
│   ├── logs/                    # Logs do sistema
│   ├── shadow_control.py        # Controle principal
│   └── signal_loop.py           # Loop de sinais
├── data/                        # Dados processados
│   ├── processed/               # Features e labels finais
│   ├── raw/                     # Dados históricos Binance
│   └── unified/                 # Dataset unificado BTC+ETH
├── apex_lite/                   # Módulos core
│   ├── features/                # Pipeline de features
│   ├── models/                  # Modelos ML
│   ├── risk/                    # Gerenciamento de risco
│   └── utils/                   # Utilitários
└── docs/                        #  Documentação histórica e complementar
    ├── APEX-LITE.MD             # Documentação técnica detalhada
    ├── APEX_IMPLEMENTATION_CHECKLIST.md # Checklist de implementação
    ├── DIAGNOSTIC_REPORT.md     # Relatórios de diagnóstico
    ├── PROGRESS_REPORT.md       # Histórico de progresso
    ├── STATUS_PROJETO_README.md # Status final do projeto
    ├── Train.md                 # Documentação de treinamento
    └── README.md                # Índice da documentação
```

### **Arquivos Críticos**
- `services/apex-lite/configs/system.yaml` - Configuração principal
- `services/apex-lite/shadow_control.py` - Controle do sistema
- `services/apex-lite/logs/shadow.log` - Logs do serviço
- `artifacts/` - Modelos treinados e métricas
- `data/processed/` - Dados finais processados

---

##  **PRÓXIMAS FASES DISPONÍVEIS**

### **1.  Paper Trading (Recomendado)**
- Execução simulada com capital virtual
- Validação de latência e slippage
- Tracking de P&L detalhado
- **Tempo:** 2-3 semanas

### **2.  Web Dashboard**
- Interface de monitoramento em tempo real
- API REST para integração
- Relatórios automatizados
- **Tempo:** 4-5 semanas

### **3.  Multi-Asset Expansion**
- Adicionar ADA, SOL, MATIC, etc.
- Portfolio diversificado
- Correlação entre ativos
- **Tempo:** 3-4 semanas

### **4.  Live Trading (Futuro)**
- Operação com capital real
- Integração Binance API
- **Pré-requisito:** Paper trading validado
- **Tempo:** 4-6 semanas

---

##  **SUPORTE E MANUTENÇÃO**

### **Projeto Privado - 2 Desenvolvedores**
- ‍ **Desenvolvedor Principal:** Implementação e arquitetura
-  **AI Assistant:** Documentação e suporte técnico
-  **Comunicação:** Telegram integrado
-  **Documentação:** READMEs atualizados

### **Monitoramento Diário**
1. Verificar `python shadow_control.py status`
2. Revisar `python shadow_control.py audit`
3. Acompanhar notificações Telegram
4. Executar `python tools/health_check.py`

### **Troubleshooting**
-  Ver `AGENTS/TROUBLESHOOTING.md`
-  Ver `AGENTS/ARCHITECTURE.md`
-  Ver `AGENTS/OPERATIONS.md`
-  Ver `AGENTS/LLM_GUIDELINES.md` (Para LLMs)
-  Ver `services/apex-lite/SHADOW_SIGNALS_GUIDE.md`
-  Ver `docs/README.md` (Documentação histórica)

---

## Resumo de funcionalidades

- Pipeline de dados, engenharia de features e backtest em execução
- Ensemble de modelos com calibração isotônica
- Geração de sinais isolados (shadow) opcional
- Integração opcional com Telegram para notificações
- Documentação técnica disponível em docs/

Observação: Resultados citados são de backtests históricos e não garantem desempenho futuro.

```
# Execução em modo paper (exemplo)
python main.py --mode paper
```

---

##  **PRÓXIMOS PASSOS - FASE DE TREINAMENTO**

### ** CONCLUÍDO**
1.  Pipeline de dados pronto
2.  Features e labels gerados (60.837 amostras)
3.  Validação de qualidade dos dados
4.  Arquivos prontos para treinamento

### ** PRÓXIMA FASE: TREINAMENTO DE MODELOS**
1.  **Unificar dataset** (BTC + ETH, filtrar Hold)
2.  **Treinar especialistas LGBM**:
   - Breakout Expert (600 estimators)
   - Trend Expert (800 estimators)
3.  **Implementar gating** (LogReg L2)
4.  **Calibração isotônica** das probabilidades
5.  **Otimizar thresholds** por Expected Value

### ** BACKTEST E VALIDAÇÃO**
1.  **Backtest papel** com custos reais
2.  **Métricas alvo**: PF ≥1.4, Sharpe ≥1.5, DD ≤8%
3.  **Validação cruzada** com Purged K-Fold
4.  **Sistema de sinais** isolado

### ** DEPLOY FINAL**
1.  **Shadow signals** (geração isolada)
2.  **Sistema de risco** com kill-switch
3.  **Telegram bot** para notificações
4.  **Monitoramento** conforme necessidade

---

## Notas metodológicas

- Triple-barrier labeling
- Ensemble learning com especialistas
- Gestão de risco: kill-switch e sizing por volatilidade
- Backtesting: Purged K-Fold e validação cruzada

Observação: este projeto não fornece projeções financeiras nem comparações com fundos; foque em validação técnica e análise de backtests.

---

##  **CONTRIBUIÇÃO**

Contribuições são bem-vindas! Por favor:

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

---

##  **LICENÇA**

Este projeto está licenciado sob a MIT License - veja o arquivo [LICENSE](LICENSE) para detalhes.

---

##  **LINKS ÚTEIS**

### **Documentação Principal**
-  [Documentação para LLMs](AGENTS/) - Diretrizes e arquitetura
-  [Documentação Histórica](docs/) - Relatórios e status
-  [Scripts Utilitários](scripts/) - Ferramentas de desenvolvimento

### **Documentos Específicos**
-  [Checklist de Implementação](docs/APEX_IMPLEMENTATION_CHECKLIST.md)
-  [Relatório de Progresso](docs/PROGRESS_REPORT.md)
-  [Relatório de Diagnóstico](docs/DIAGNOSTIC_REPORT.md)
-  [Status do Projeto](docs/STATUS_PROJETO_README.md)
-  [Documentação Técnica](docs/APEX-LITE.MD)
-  [Guia de Treinamento](docs/Train.md)

---

---

**Última atualização**: 15/08/2025 - documentação revisada; execução depende da configuração e do ambiente.