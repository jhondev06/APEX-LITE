# APEX-Lite Shadow Signals Guide

## Visão Geral

O sistema Shadow Signals do APEX-Lite opera em modo completamente isolado, gerando sinais de trading em arquivos JSONL sem execução automática. Este guia detalha a operação, monitoramento e critérios de promoção.

## Comandos Principais

### 1. Controle do Sistema

```bash
# Iniciar Shadow Signals (5min interval)
python shadow_control.py start

# Verificar status
python shadow_control.py status

# Parar sistema
python shadow_control.py stop

# Auditoria EV diária
python shadow_control.py audit

# Verificar isolamento
python shadow_control.py isolation
```

### 2. Comandos Manuais (Alternativos)

```bash
# 1) Fixar τ aplicado (já configurado: τ=0.510)
# Verificar: configs/system.yaml

# 2) Ligar SHADOW manualmente
python signal_loop.py --cfg configs/system.yaml --outdir signals/outbox --interval 300 > logs/shadow.log 2>&1 &
echo $! > logs/shadow.pid

# 3) Monitorar logs
tail -f logs/shadow.log

# 4) Auditoria EV diária
python tools/shadow_eval.py --signals-dir signals/outbox --h 60 --sessions LON,NY --out artifacts/SHADOW_METRICS.json

# 5) Ver métricas
cat artifacts/SHADOW_METRICS.json | python -m json.tool

# 6) Encerrar shadow
kill $(cat logs/shadow.pid) && rm -f logs/shadow.pid
```

## Estrutura de Arquivos

```
services/apex-lite/
├── configs/
│   └── system.yaml          # τ=0.510, mode: signal-only
├── tools/
│   ├── shadow_eval.py        # Auditoria EV por sessão
│   └── preflight_isolation.sh # Verificação isolamento
├── data/
│   ├── BTCUSDT_prices.parquet # Dados preços BTC
│   └── ETHUSDT_prices.parquet # Dados preços ETH
├── signals/outbox/           # Sinais JSONL isolados
├── logs/
│   ├── shadow.log           # Log do sistema
│   └── shadow.pid           # PID do processo
├── artifacts/
│   └── SHADOW_METRICS.json  # Métricas EV diárias
├── shadow_control.py        # Script controle
└── signal_loop.py          # Loop principal
```

## Formato dos Sinais

Cada sinal é salvo como arquivo JSONL individual:

```json
{
  "ts": 1642896000000,
  "symbol": "BTCUSDT",
  "side": "BUY",
  "confidence": 0.73,
  "price": 43250.50,
  "session": "LON",
  "features_hash": "abc123...",
  "model_version": "1.0.0"
}
```

##  Auditoria EV

### Métricas Calculadas

- **EV (Expected Value)**: Retorno médio por sinal
- **PF (Profit Factor)**: Razão ganhos/perdas
- **Win Rate**: Taxa de acerto
- **N**: Número de sinais

### Sessões de Trading

- **LON**: 07:00-11:30 UTC (Londres)
- **NY**: 13:00-20:00 UTC (Nova York)
- **OFF**: Fora das sessões (ignorado)

### Exemplo de Métricas

```json
{
  "LON": {
    "n": 45,
    "ev": 0.0023,
    "pf": 1.34,
    "win": 0.56
  },
  "NY": {
    "n": 38,
    "ev": 0.0018,
    "pf": 1.28,
    "win": 0.53
  },
  "global": {
    "n": 83,
    "ev": 0.0021,
    "win": 0.54
  }
}
```

## Critérios GO/NO-GO

### GO - Telegram ON (Alertas)

**Condições (TODAS devem ser atendidas):**

1. **EV por Sessão**: LON.ev ≥ 0 E NY.ev ≥ 0 por 3 dias corridos
   - Preferível: ≥ +0.5 bps (0.0005)

2. **Volume Mínimo**: LON.n ≥ 30 E NY.n ≥ 30 sinais

3. **Win Rate Global**: global.win ≥ 0.52 (52%)

4. **Calibração**: KS recalibrado nos últimos 30d (p-value ≥ 0.05)

5. **Isolamento**: Verificação de isolamento OK

### GO - Paper Exec (Futuro)

**Condições adicionais:**

1. **Performance Shadow**: PF_shadow ≥ 1.4 E DD_shadow ≤ 8%

2. **Estabilidade**: Métricas estáveis por 7 dias

3. **Isolamento**: Zero falhas de isolamento

###  NO-GO (Pausa e Investigar)

**Condições de parada:**

1. **EV Negativo**: Qualquer sessão com ev < 0 por 2 dias seguidos

2. **Win Rate Baixo**: global.win < 0.50 por 2 dias

3. **Calibração**: KS < 0.05 (modelo descalibrado)

4. **Dados**: Mudanças no price-feed quebrando realized_ret

5. **Isolamento**: Qualquer rastro de bus/exec encontrado

##  Verificação de Isolamento

### Padrões Proibidos

- `nats`, `redis`, `kafka`
- `/order`, `websocket.*order`
- `rabbitmq`, `zeromq`, `mqtt`
- `broker.*connect`, `exchange.*connect`

### Comando de Verificação

```bash
# Verificação automática
python shadow_control.py isolation

# Verificação manual
grep -RIE "nats|redis|kafka|/order|websocket.*order" . || echo "OK: sem bus/exec"
```

## Rotina de Monitoramento

### Diária

1. **Status**: `python shadow_control.py status`
2. **Auditoria**: `python shadow_control.py audit`
3. **Verificar métricas**: Analisar `artifacts/SHADOW_METRICS.json`
4. **Logs**: Verificar `logs/shadow.log` para erros

### Semanal

1. **Isolamento**: `python shadow_control.py isolation`
2. **Limpeza**: Arquivar sinais antigos (>30 dias)
3. **Backup**: Backup de métricas e configurações

### Mensal

1. **Recalibração**: Executar calibração isotônica
2. **Otimização τ**: Re-executar scan_tau_ev se necessário
3. **Review**: Análise completa de performance

##  Troubleshooting

### Shadow Signals não inicia

```bash
# Verificar logs
cat logs/shadow.log

# Verificar configuração
cat configs/system.yaml | grep -A5 -B5 "mode\|tau_auto"

# Verificar dependências
python -c "import pandas, numpy, yaml, joblib; print('OK')"
```

### Sem sinais gerados

```bash
# Verificar diretório
ls -la signals/outbox/

# Verificar dados
ls -la data/*_prices.parquet

# Verificar modelos
ls -la models/ artifacts/
```

### Métricas EV zeradas

```bash
# Verificar sinais
cat signals/outbox/*.jsonl | head -5

# Verificar dados de preços
python -c "import pandas as pd; print(pd.read_parquet('data/BTCUSDT_prices.parquet').head())"
```

## Mantras

> **"APEX-Lite decide (CRYPTO, isolado). Medir > mexer. Ego abaixo do kill-switch."**

### Princípios

1. **Isolamento Total**: Sem bus/exec automático
2. **Medição Primeiro**: EV real > teorias
3. **Conservadorismo**: GO/NO-GO rigoroso
4. **Transparência**: Logs e métricas completos
5. **Robustez**: Sistema à prova de falhas

---

##  Suporte

Para dúvidas ou problemas:

1. Verificar logs: `logs/shadow.log`
2. Executar diagnósticos: `python shadow_control.py status`
3. Verificar isolamento: `python shadow_control.py isolation`
4. Consultar este guia

**Status**: Sistema pronto para Shadow Signals
**Versão**: APEX-Lite v1.0.0
**Data**: 2025-01-15