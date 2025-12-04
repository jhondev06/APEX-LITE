# APEX-Lite: Guia de Troubleshooting

<!-- badges removed to maintain neutral documentation -->
<!-- badges removed to maintain neutral documentation -->
<!-- badges removed to maintain neutral documentation -->
<!-- badge removed -->
<!-- badge removed -->

##  Visão Geral

Guia completo para diagnóstico e resolução de problemas no sistema APEX-Lite. Este documento cobre os problemas mais comuns e suas soluções para manter o processo ativo de geração de sinais conforme configuração.

---

##  Problemas Críticos

### 1. Shadow Signals não está rodando

#### Sintomas
- `python shadow_control.py status` retorna "Not running"
- Nenhum sinal novo em `signals/outbox/`
- Telegram não recebe notificações

#### Diagnóstico
```bash
# Verificar se processo existe
ps aux | grep signal_loop.py

# Verificar logs para erros
tail -50 logs/shadow.log

# Verificar health check
python tools/health_check.py
```

#### Soluções

Solução 1: reiniciar o sistema
```bash
cd services/apex-lite
python shadow_control.py start
```

Solução 2: em caso de falha, verificar dependências
```bash
# Verificar modelos
ls -la models/apex_isotonic.joblib

# Verificar configuração
python -c "import yaml; print(yaml.safe_load(open('configs/system.yaml')))"

# Verificar dados
ls -la ../../data/processed/
```

Solução 3: reinício completo
```bash
# Parar forçadamente
python shadow_control.py stop
kill -9 $(pgrep -f signal_loop.py) 2>/dev/null || true

# Aguardar 5 segundos
sleep 5

# Iniciar novamente
python shadow_control.py start
```

---

### 2. Performance degradada

#### Sintomas
- Sharpe Ratio < 1.5 por vários dias
- Win Rate < 50%
- Drawdown > 8%
- EV negativo consistente

#### Diagnóstico
```bash
# Auditoria detalhada
python shadow_control.py audit --detailed

# Verificar sinais recentes
find signals/outbox/ -name "*.jsonl" -mtime -7 | xargs cat | jq '.'

# Verificar calibração
python -c "import joblib; model=joblib.load('models/apex_isotonic.joblib'); print('Modelo OK')"
```

#### Soluções

Solução 1: verificar drift de mercado
```bash
# Analisar performance por período
python tools/performance_analysis.py --days 30

# Se drift confirmado, considerar recalibração
# (Apenas se performance < targets por 7+ dias)
```

Solução 2: verificar threshold
```bash
# Verificar se τ ainda é ótimo
python tools/check_tau_drift.py

# Se necessário, reotimizar
# python tools/scan_tau_ev.py --recent-data
```

Solução 3: pausa temporária
```bash
# Se performance muito ruim (Sharpe < 1.0)
python shadow_control.py stop

# Investigar antes de reiniciar
```

---

### 3. Telegram não funciona

#### Sintomas
- Sem notificações no Telegram
- Smoke test falha
- Logs mostram erros de conexão

#### Diagnóstico
```bash
# Testar conexão
python smoke_test_telegram.py

# Verificar variáveis de ambiente
echo $TELEGRAM_BOT_TOKEN
echo $TELEGRAM_CHAT_ID

# Verificar configuração
grep -A5 "telegram:" configs/system.yaml
```

#### Soluções

Solução 1: reconfigurar credenciais
```bash
# Definir variáveis corretas
export TELEGRAM_BOT_TOKEN="seu_token_aqui"
export TELEGRAM_CHAT_ID="seu_chat_id_aqui"

# Testar novamente
python smoke_test_telegram.py
```

Solução 2: verificar bot
- Verificar se bot ainda existe no @BotFather
- Verificar se chat_id está correto
- Testar envio manual via API

Solução 3: desabilitar temporariamente
```yaml
# Em configs/system.yaml
outputs:
  telegram:
    enabled: false  # Desabilitar se necessário
```

---

##  Problemas Comuns

### 4. Espaço em disco baixo

#### Sintomas
- Sistema lento
- Falhas ao salvar sinais
- Logs de "No space left on device"

#### Diagnóstico
```bash
# Verificar espaço
df -h .

# Verificar arquivos grandes
du -sh * | sort -hr

# Verificar logs
ls -lh logs/
```

#### Soluções
```bash
# Limpeza automática
bash tools/prune_retention.sh

# Rotacionar logs grandes
bash tools/roll_logs.sh

# Remover sinais antigos (> 60 dias)
find signals/outbox/ -name "*.jsonl" -mtime +60 -delete

# Limpar cache Python
find . -name "__pycache__" -type d -exec rm -rf {} +
find . -name "*.pyc" -delete
```

---

### 5. Latência alta

#### Sintomas
- Sinais demoram > 10s para gerar
- Logs mostram timeouts
- CPU alta constantemente

#### Diagnóstico
```bash
# Verificar uso de recursos
top -p $(pgrep -f signal_loop.py)

# Testar latência
time python -c "from signal_loop import generate_signal; print('OK')"

# Verificar I/O
iostat -x 1 5
```

#### Soluções
```bash
# Reiniciar sistema
python shadow_control.py restart

# Verificar se SSD está funcionando
# Considerar aumentar RAM se < 8GB

# Otimizar configuração se necessário
# (Reduzir features ou aumentar intervalo)
```

---

### 6. Modelos corrompidos

#### Sintomas
- Erros ao carregar modelos
- Predições inconsistentes
- Falhas na calibração

#### Diagnóstico
```bash
# Testar carregamento
python -c "import joblib; joblib.load('models/apex_isotonic.joblib')"

# Verificar integridade
ls -la models/
md5sum models/*.joblib
```

#### Soluções
```bash
# Restaurar backup
cp models/backup/isotonic_YYYYMMDD.joblib models/apex_isotonic.joblib

# Caso não haja backup, considerar retreinamento
# (apenas em último caso)
# python tools/calibrate_isotonic.py --in artifacts/valid_preds.parquet --out models/apex_isotonic.joblib
```

---

##  Ferramentas de Diagnóstico

### Health check completo
```bash
# Verificação completa do sistema
python tools/health_check.py

# Saída esperada:
#  Shadow Signals: Running (PID: XXXX)
#  Models: Loaded successfully
#  Data: Available and recent
#  Disk Space: XX% available
#  Telegram: Connected
```

### Logs detalhados
```bash
# Ver logs em tempo real
tail -f logs/shadow.log

# Buscar erros específicos
grep -i "error\|exception\|failed" logs/shadow.log | tail -10

# Ver logs por período
grep "$(date +%Y-%m-%d)" logs/shadow.log
```

### Status detalhado
```bash
# Status completo
python shadow_control.py status --verbose

# Auditoria de performance
python shadow_control.py audit

# Verificar isolamento
bash tools/preflight_isolation.sh
```

---

##  Monitoramento Preventivo

### Alertas automáticos

#### Configurar monitoramento
```bash
# Adicionar ao crontab para verificação a cada 5 minutos
# */5 * * * * cd /path/to/APEX/services/apex-lite && python tools/health_check.py --alert
```

#### Métricas de alerta
- Uptime: < 99% em 24h
- Latência: > 10s por sinal
- Espaço: < 10% disponível
- Performance: Sharpe < 1.5 por 3 dias
- Taxa de erro: > 1% em 24h

### Backup automático
```bash
# Script de backup diário
#!/bin/bash
DATE=$(date +%Y%m%d)
cp configs/system.yaml "configs/backup/system_${DATE}.yaml"
cp models/apex_isotonic.joblib "models/backup/isotonic_${DATE}.joblib"

# Manter apenas últimos 7 backups
ls -t configs/backup/system_*.yaml | tail -n +8 | xargs rm -f
ls -t models/backup/isotonic_*.joblib | tail -n +8 | xargs rm -f
```

---

##  Procedimentos de Emergência

### Sistema completamente travado

#### Passo 1: parar serviços
```bash
# Kill todos os processos relacionados
pkill -f signal_loop.py
pkill -f shadow_control.py

# Verificar se parou
ps aux | grep -E "signal_loop|shadow_control"
```

#### Passo 2: verificar integridade
```bash
# Verificar arquivos críticos
ls -la configs/system.yaml
ls -la models/apex_isotonic.joblib
ls -la ../../data/processed/

# Testar carregamento
python -c "import yaml; yaml.safe_load(open('configs/system.yaml'))"
python -c "import joblib; joblib.load('models/apex_isotonic.joblib')"
```

#### Passo 3: reinício limpo
```bash
# Aguardar 30 segundos
sleep 30

# Health check antes de iniciar
python tools/health_check.py

# Iniciar sistema
python shadow_control.py start

# Verificar se iniciou corretamente
sleep 10
python shadow_control.py status
```

### Corrupção de dados

#### Caso os dados processados estejam corrompidos
```bash
# Verificar integridade
python -c "import pandas as pd; df=pd.read_parquet('../../data/processed/BTCUSDT.parquet'); print(f'Shape: {df.shape}')"

# Se corrompido, reprocessar
# cd ../..
# python start_data_ingestion.py
# python process_features_labels_fixed.py
```

#### Caso os modelos estejam corrompidos
```bash
# Restaurar backup mais recente
ls -t models/backup/isotonic_*.joblib | head -1
cp $(ls -t models/backup/isotonic_*.joblib | head -1) models/apex_isotonic.joblib

# Verificar se funcionou
python -c "import joblib; joblib.load('models/apex_isotonic.joblib'); print('OK')"
```

---

##  Escalação de Problemas

### Nível 1: problemas operacionais
- Sistema não responde
- Performance temporariamente degradada
- Alertas de monitoramento
- Ação: seguir procedimentos deste guia

### Nível 2: problemas técnicos
- Falhas persistentes de modelo
- Corrupção de dados
- Problemas de calibração
- Ação: análise técnica detalhada + possível recalibração

### Nível 3: problemas arquiteturais
- Mudanças significativas de mercado
- Necessidade de novos modelos
- Expansão para novos assets
- Ação: planejamento e desenvolvimento

---

##  Checklist de Troubleshooting

### Verificação rápida (2 minutos)
- [ ] `python shadow_control.py status`
- [ ] `tail -10 logs/shadow.log`
- [ ] `df -h .` (espaço em disco)
- [ ] `python smoke_test_telegram.py`

### Diagnóstico completo (10 minutos)
- [ ] `python tools/health_check.py`
- [ ] `python shadow_control.py audit`
- [ ] Verificar sinais gerados nas últimas 24h
- [ ] Verificar integridade dos modelos
- [ ] Verificar logs de erro

### Recovery (30 minutos)
- [ ] Backup de configurações atuais
- [ ] Parar sistema completamente
- [ ] Verificar integridade de dados
- [ ] Restaurar backups se necessário
- [ ] Reiniciar sistema
- [ ] Validar operação por 1 hora

---

## Status do troubleshooting

Guia validado

- Cobertura: maioria dos problemas conhecidos
- Tempo de resolução: tipicamente < 30 minutos
- Procedimentos: testados em ambiente controlado
- Escalação: definida para projeto privado
- Manutenção: atualizado periodicamente

APEX-Lite: guia de troubleshooting disponível.