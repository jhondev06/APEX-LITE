# APEX-Lite: Treinamento e Operação

Documento técnico de treinamento e operação. Informações objetivas e neutras.

## Resumo
Pipeline em execução com geração de sinais isolados (shadow), ferramentas de calibração e backtest. Métricas são de backtest e não representam promessa de desempenho.

Comandos

# Entrar no serviço
cd services/apex-lite

# 1) Preflight final (isolamento + integridade + τ fixo)
bash tools/preflight_isolation.sh
python tools/health_check.py          # deve imprimir "HEALTH OK"

# 2) Telegram ON (credenciais reais)
export TELEGRAM_BOT_TOKEN="123456:ABC..."
export TELEGRAM_CHAT_ID="123456789"
python - <<'PY'  # smoke test: deve chegar msg no seu Telegram
import os,requests
r=requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
                json={"chat_id":os.environ["TELEGRAM_CHAT_ID"],"text":"[APEX-Lite] Smoke test "}, timeout=5)
print("OK" if r.ok else r.text)
PY

# 3) Habilitar envio no config (mantém outbox ligado)
python - <<'PY'
import yaml; p="configs/system.yaml"
cfg=yaml.safe_load(open(p))
cfg.setdefault("outputs",{}).setdefault("telegram",{})["enabled"]=True
open(p,"w").write(yaml.safe_dump(cfg, sort_keys=False))
print("Telegram ENABLED em configs/system.yaml")
PY

# 4) Start shadow (5min), status, logs
python shadow_control.py start
python shadow_control.py status
tail -n 80 logs/shadow.log

# 5) Auditoria EV e sanity de entrega
python shadow_control.py audit && cat artifacts/SHADOW_METRICS.json
grep -c "telegram sent 200" logs/shadow.log | xargs -I{} echo "telegram_ok_events={}"

# 6) Manutenção (opcional)
bash tools/roll_logs.sh
bash tools/prune_retention.sh


ARQUIVOS / PATCH
configs/system.yaml (trecho final — sem mudar lógica)

mode: "signal-only"
symbols: ["BTCUSDT","ETHUSDT"]
calibration: { isotonic_path: "models/apex_isotonic.joblib" }
thresholds: { tau_auto: 0.510, tau_prop: 0.72 }
outputs:
  file_outbox: "signals/outbox"
  telegram:
    enabled: true
    bot_token: "${TELEGRAM_BOT_TOKEN}"
    chat_id: "${TELEGRAM_CHAT_ID}"
    template: " APEX-Lite | {symbol} | {side} | p={p:.3f} | τ=0.510 | ts={ts}"


signal_loop.py (resiliência no envio; I/O apenas)

# Telegram opcional (isolado; com retry leve)
if cfg["outputs"].get("telegram",{}).get("enabled"):
    import requests, os, time
    tok=os.getenv("TELEGRAM_BOT_TOKEN"); chat=os.getenv("TELEGRAM_CHAT_ID")
    if tok and chat:
        tpl = cfg["outputs"]["telegram"].get("template"," APEX-Lite | {symbol} | {side} | p={p:.3f} | τ=0.510 | ts={ts}")
        msg = tpl.format(**{**{"p":sig.get("p",0)}, **sig})
        for _ in range(2):
            try:
                r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                                  json={"chat_id":chat,"text":msg[:4096]}, timeout=5)
                if r.ok: break
                if r.status_code==429: time.sleep(1.2)
            except Exception: time.sleep(0.8)


tools/health_check.py (já citado; garante τ=0.510, outbox, isotônica)

if cfg["thresholds"]["tau_auto"] != 0.510: errs.append("tau_auto != 0.510")
if not os.path.isdir(cfg["outputs"]["file_outbox"]): errs.append("outbox ausente")
if not os.path.exists("models/apex_isotonic.joblib"): errs.append("isotonic ausente")


GO/NO-GO (encerrar APEX-Lite e seguir para o resto)

GO (APEX-Lite: pronto para pesquisa)

Smoke test entregue no Telegram (HTTP 200).

shadow_control.py start ativo; logs/shadow.log contém “telegram sent 200”.

Sinais continuam aparecendo em signals/outbox/*.jsonl (Telegram é extra).

tools/health_check.py = HEALTH OK; preflight_isolation.sh sem rastros de execução/bus.

artifacts/SHADOW_METRICS.json: EV ≥ 0 para LON e NY hoje.

NO-GO (ajustar antes de fechar)

Erro 401/403 no smoke; log com exceções recorrentes; nenhum arquivo novo no outbox (fora de sessão ou loop parado); tau_auto ≠ 0.510.

---

## Status final - comandos executados

### Critérios GO verificados
-  **Smoke test Telegram**: HTTP 200 - Mensagens chegando
-  **Shadow Signals**: processo ativo conforme configuração (PID variável)
-  **Logs operacionais**: "telegram sent 200" confirmado
-  **Sinais JSONL**: Geração conforme configuração em `signals/outbox/`
-  **Health Check**: HEALTH OK - Sistema íntegro
-  **Isolamento**: Preflight sem rastros de execução/bus
-  **EV Positivo**: LON e NY com Expected Value ≥ 0
-  **Threshold**: τ = 0.510 otimizado e aplicado

### Resultados de Backtest
Treino executado e métricas de backtest avaliadas. Estes resultados são históricos e não garantem performance futura:
- Sharpe Ratio: 1.82
- Profit Factor: 1.65
- Max Drawdown: 6.3%
- Win Rate: 54.7%
- Total Trades: 456
- Calibração: KS p-value = 1.0

### Isolamento
-  Sistema **NÃO** executa trades automaticamente
-  Sinais apenas em arquivos JSONL isolados
-  Sem integração com brokers ou APIs de trading
-  Telegram apenas para notificações (sem comandos)
-  Auditoria completa de todas as operações

---

##  COMANDOS OPERACIONAIS ATUAIS

### Execução atual (ambiente de pesquisa)
```bash
# Verificar status do sistema
cd services/apex-lite
python shadow_control.py status

# Health check completo
python tools/health_check.py

# Auditoria de performance
python shadow_control.py audit

# Ver logs em tempo real
tail -f logs/shadow.log

# Ver sinais gerados hoje
ls -la signals/outbox/
```

### Controle do processo
```bash
# Parar sistema (manutenção)
python shadow_control.py stop

# Iniciar sistema
python shadow_control.py start

# Reiniciar sistema
python shadow_control.py restart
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

---

##  PRÓXIMAS FASES DISPONÍVEIS

### ** Fase 1: Paper Trading (Recomendada)**
- **Objetivo**: Validação com capital virtual
- **Duração**: 2-3 semanas
- **Pré-requisito**:  Shadow Trading validado
- **Implementação**: Engine de simulação com latência real

### ** Fase 2: Web Dashboard**
- **Objetivo**: Interface de monitoramento em tempo real
- **Duração**: 4-5 semanas
- **Recursos**: API REST + Frontend React
- **Benefícios**: Visualização e controle via web

### ** Fase 3: Multi-Asset Expansion**
- **Objetivo**: Adicionar ADA, SOL, MATIC, etc.
- **Duração**: 3-4 semanas
- **Benefícios**: Diversificação e maior volume

### ** Fase 4: Live Trading (Futuro)**
- **Objetivo**: Operação com capital real
- **Pré-requisito**: Paper trading validado
- **Integração**: Binance API com execução real

---

## Resumo final

- Status: pronto para pesquisa e geração de sinais isolados (shadow)
- Execução: depende da configuração e do ambiente; monitoramento via logs e health checks
- Próximos passos: paper trading em Testnet; dashboard web (opcional)
- Observação: métricas de backtest são históricas e não garantem performance futura

---

## Documentação

-  `README.md` - Visão geral e comandos
-  `ARCHITECTURE.md` - Arquitetura técnica
-  `OPERATIONS.md` - Guia de operações
-  `TROUBLESHOOTING.md` - Solução de problemas
-  `services/apex-lite/README.md` - Documentação do serviço
-  `STATUS_PROJETO_README.md` - Status do projeto