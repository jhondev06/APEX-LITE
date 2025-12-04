# APEX-Lite Service: Geração de Sinais Isolada

Documento técnico do serviço APEX-Lite. Informações objetivas, sem emojis e sem linguagem promocional.

##  Status Atual

### Shadow signals
- **PID:** variável (definido em tempo de execução)
- **Intervalo:** 5 minutos
- **Assets:** BTCUSDT, ETHUSDT
- **Sessões:** LON (07:00-11:30), NY (13:00-20:00) UTC
- **Threshold:** τ = 0.510 (otimizado por EV)
- **Telegram:** notificações conforme configuração
- **Logs:** `logs/shadow.log` (registro contínuo)

### Métricas de backtest

Métricas referentes a backtests específicos. Consulte `artifacts/bt_metrics.json` e `artifacts/BT_SUMMARY.md` para relatórios gerados pelos scripts em `tools/`.

### Isolamento
-  Sinais apenas em `signals/outbox/*.jsonl`
-  Sem execução automática
-  Sem integração com brokers
-  Auditoria EV diária (conforme configuração)

## Visão Geral Técnica

Sistema com foco em engenharia e composição de modelos:
- Ensemble ML: Breakout + Trend + Gating
- Calibração: Isotônica
- Otimização: thresholds por Expected Value (por sessão)
- Risk Management: stops com ATR e cooldowns
- Shadow Trading: geração de sinais isolada
- Monitoramento: health checks e auditoria automática

## Stack Tecnológica
- Linguagem: Python 3.10+
- Dados/Numérico: pandas, numpy
- Modelagem: scikit-learn, LightGBM
- Visualização/Relatórios: matplotlib, seaborn
- Configuração/Serialização: yaml, joblib
- Execução/Sinais: ccxt (opcional, paper), Telegram (opcional)
- Infra: logs estruturados, scripts CLI

## Princípios de Design
- Reprodutibilidade: scripts de pipeline e artifacts versionados
- Isolamento: sinais gerados em arquivos, sem execução automática
- Observabilidade: logs padronizados e relatórios de backtest
- Modularidade: ingestão, features, modelos, gating, backtest
- Portabilidade: sem dependências MT5; adapters de execução suportados: paper e ccxt

## Contrato de Features (Schema)

Para garantir compatibilidade entre treinamento e inferência, o projeto mantém um contrato de features:
- Persistência: nomes das features usadas no treinamento são salvos em `data/processed/*_feature_names.txt`.
- Alinhamento automático na inferência: scripts aplicam alinhamento antes de predizer (adiciona colunas faltantes com 0.0, remove extras e reordena conforme o schema).
  - Implementado em: `tools/make_valid_preds.py`, `generate_valid_preds.py`, `backtest.py`.
- Verificação de contrato:
  - `tools/health_check.py`: `check_feature_schema()` compara features geradas com o arquivo de nomes e reporta OK/NOK.
  - `scripts/test_system.py`: `test_feature_schema_contract()` integra a verificação ao teste de sistema.
- Atualização de schema:
  - Ao re-treinar com novo conjunto de features, salve os arquivos `*_feature_names.txt` e rode o health check e os testes.
  - Opcional: versionar o schema (hash/data) e exigir re-treino quando houver mudanças.

##  Estrutura

```
services/apex-lite/
├── tools/                    # Ferramentas de calibração e otimização
│   ├── make_valid_preds.py   # Gerar predições de validação
│   ├── calibrate_isotonic.py # Calibração isotônica
│   ├── scan_tau_ev.py        # Otimização de τ por EV
│   ├── apply_tau.py          # Aplicar τ na config
│   └── summarize_bt.py       # Resumo de backtest
├── configs/                  # Configurações
│   ├── system.yaml           # Config do sistema
│   ├── training.yaml         # Config de treinamento
│   └── backtest.yaml         # Config de backtest
├── artifacts/                # Artefatos gerados
├── models/                   # Modelos salvos
├── signals/outbox/           # Sinais gerados (isolado)
├── backtest.py               # Sistema de backtest
└── signal_loop.py            # Loop de sinais isolado
```

##  Comandos

### Execução atual (ambiente de pesquisa)
```bash
# Entrar no diretório
cd services/apex-lite

# Verificar status do sistema
python shadow_control.py status

# Seguir logs
tail -f logs/shadow.log

# Auditoria de performance
python shadow_control.py audit

# Health check completo
python tools/health_check.py
```

### Controle do processo
```bash
# Parar Shadow Signals
python shadow_control.py stop

# Iniciar Shadow Signals
python shadow_control.py start

# Reiniciar sistema
python shadow_control.py restart

# Status detalhado
python shadow_control.py status --verbose
```

### Monitoramento de sinais
```bash
# Ver sinais gerados hoje
ls -la signals/outbox/

# Contar sinais por dia
find signals/outbox/ -name "*.jsonl" | wc -l

# Últimos sinais gerados
ls -t signals/outbox/*.jsonl | head -5

# Conteúdo do último sinal
tail -1 $(ls -t signals/outbox/*.jsonl | head -1)
```

### Manutenção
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

### **Comandos de Desenvolvimento (Histórico)**
<details>
<summary>Clique para ver comandos de setup inicial (já executados)</summary>

```bash
# 1. Gerar predições de validação ( Concluído)
python tools/make_valid_preds.py --cfg configs/training.yaml --out artifacts/valid_preds.parquet

# 2. Calibração isotônica ( Concluído)
python tools/calibrate_isotonic.py --in artifacts/valid_preds.parquet --out models/apex_isotonic.joblib

# 3. Otimização de τ por EV ( Concluído)
python tools/scan_tau_ev.py --preds artifacts/valid_preds.parquet --sessions LON,NY --out artifacts/tau_ev.csv

# 4. Aplicar τ otimizado ( Concluído)
python tools/apply_tau.py --tau artifacts/tau_ev.csv --cfg configs/system.yaml

# 5. Backtest final ( Concluído)
python backtest.py --cfg configs/backtest.yaml --out artifacts/bt_metrics.json
```
</details>

##  Configurações

### Custos de Transação
- **Fees:** 5 basis points
- **Slippage:** 1 basis point

### Guardas de Risco
- **Cooldown:** 5 minutos entre trades
- **Time Stop:** 60 minutos máximo por posição
- **Take Profit:** 1.2x ATR
- **Stop Loss:** 1.0x ATR

### Sessões de Trading (UTC)
- **Londres:** 07:00-11:30
- **Nova York:** 13:00-20:00

## Critérios GO/NO-GO

Os critérios de avaliação (Profit Factor, Sharpe, Drawdown, Win Rate e número de trades) são reportados pelos artifacts do backtest. Consulte:
- artifacts/bt_metrics.json
- artifacts/BT_SUMMARY.md

Observação: resultados de backtest são históricos e não garantem performance futura. Recomenda-se validar com dados atualizados e janelas distintas.

### Critérios de Alerta (monitoramento contínuo)
- EV diário: < 0.5% por 3 dias consecutivos
- Drawdown: > 8% em qualquer período
- Win Rate: < 50% em janela de 50 trades
- Latência: > 10s para geração de sinais

##  Telegram (Opcional)

Para habilitar notificações Telegram:

1. Criar bot via @BotFather
2. Configurar variáveis de ambiente:
   ```bash
   export TELEGRAM_BOT_TOKEN="seu_token_aqui"
   export TELEGRAM_CHAT_ID="seu_chat_id_aqui"
   ```
3. Habilitar em `configs/system.yaml`:
   ```yaml
   outputs:
     telegram:
       enabled: true
   ```

### Isolamento

**IMPORTANTE:** Este sistema é completamente isolado:
-  Sem integração com bus de mensagens
-  Sem execução automática de trades
-  Sem conexão com brokers
-  Apenas geração de sinais em arquivos
-  Telegram opcional para notificações

##  Monitoramento

### Arquivos de Saída
- `signals/outbox/signal_YYYYMMDD_HHMMSS.jsonl` - Sinais gerados
- `artifacts/bt_metrics.json` - Métricas de backtest
- `artifacts/BT_SUMMARY.md` - Resumo legível
- `artifacts/calibration_plot.png` - Gráfico de calibração
- `artifacts/tau_ev.csv` - Otimização de thresholds

### Logs
- `logs/apex_lite.log` - Log geral
- `logs/backtest.log` - Log de backtest
- `logs/training.log` - Log de treinamento

## Próximas Fases

### Fase Atual: Shadow Trading
- Geração de sinais isolados (sem execução)
- EV por sessão (LON/NY) monitorado diariamente
- Telegram opcional para alertas

### Fase 1: Paper Trading (recomendada)
- Execução simulada com capital virtual
- Validação de latência e slippage
- Acompanhamento de P&L
- Tempo estimado: 2-3 semanas
- Pré-requisito: Shadow Trading validado

### Fase 2: Web dashboard
- Interface de monitoramento
- API REST para integração
- Relatórios automatizados
- **Tempo estimado:** 4-5 semanas

### Fase 3: Expansão multi-asset
- Adicionar ADA, SOL, MATIC, etc.
- Portfolio diversificado
- **Tempo estimado:** 3-4 semanas

### Fase 4: Live trading (futuro)
- Operação com capital real
- Integração Binance API
- **Pré-requisito:** Paper trading validado

##  Documentação adicional

### Arquivos de referência
-  `../../README.md` - Visão geral do projeto
-  `../../ARCHITECTURE.md` - Arquitetura técnica
-  `../../OPERATIONS.md` - Guia de operações
-  `../../TROUBLESHOOTING.md` - Solução de problemas
-  `../../STATUS_PROJETO_README.md` - Status do projeto

### Logs e monitoramento
- `logs/shadow.log` - Log principal do sistema
- `logs/health_check.log` - Logs de health check
- `signals/outbox/` - Sinais gerados (JSONL)
- `artifacts/bt_metrics.json` - Métricas de backtest

##  Suporte técnico

### Projeto privado - 2 desenvolvedores
- ‍ **Dev Principal:** Implementação e decisões técnicas
-  **AI Assistant:** Documentação e suporte
-  **Comunicação:** Telegram integrado

### Comandos de emergência
```bash
# Parar sistema imediatamente
python shadow_control.py stop

# Verificar se parou
python shadow_control.py status

# Reiniciar se necessário
python shadow_control.py start

# Health check completo
python tools/health_check.py
```

##  Avisos

### Isolamento e segurança
-  Sistema **NÃO** executa trades automaticamente
-  Sinais apenas em arquivos isolados
-  Sem integração com brokers
-  Telegram apenas para notificações

### Responsabilidade
- **Risco:** Trading algorítmico envolve risco de perda
- **Validação:** Sempre validar sinais antes de executar
- **Monitoramento:** Acompanhar performance diariamente
- **Manutenção:** Executar health checks regularmente

---

## Status Atual

Execução atual: geração de sinais isolados (shadow) no ambiente de pesquisa. Métricas citadas neste documento são de backtest e servem como referência histórica. Próximas etapas recomendadas: paper trading e monitoramento regular de EV por sessão.