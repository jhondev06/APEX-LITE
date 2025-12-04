# LLM Guidelines - APEX-Lite Project

## Aviso: sistema existente - evite recriar componentes

Este documento é recomendado para LLMs trabalhando no projeto APEX-Lite. O sistema está em operação para geração de sinais isolados; a função é manter, melhorar ou estender, evitando recriar do zero. Recomenda-se linguagem neutra e seguir o disclaimer do repositório.

---

## Status atual do projeto

### APEX-Lite: operação de geração de sinais isolados
- Métricas de backtest: Sharpe 1.82, PF 1.65, DD 6.3%, Win Rate 54.7%
- Shadow Signals: em execução (PID variável)
- Telegram: integração opcional para notificações
- Modelos ML: treinados e calibrados
- Backtest: relatórios disponíveis
- Monitoramento: health checks e auditorias disponíveis

### Nível de qualidade
- Metodologia: Purged K-Fold, calibração isotônica
- Isolamento: sem execução automática; sinais em JSONL
- Documentação: referências técnicas disponíveis em docs/

---

## Regras fundamentais

### 1. Evitar reimplementar componentes existentes
```
 Evite/Prefira:
- Recriar pipeline de dados
- Reimplementar modelos ML
- Refazer sistema de sinais
- Reescrever configurações
- Duplicar funcionalidades

 Prefira:
- Verificar código existente primeiro
- Preferir componentes já implementados
- Estender funcionalidades existentes
- Manter compatibilidade
```

### 2. Arquitetura core: não alterar sem justificativa
```
 Arquitetura estabelecida:
- services/apex-lite/ (sistema principal)
- Pipeline: dados → features → modelos → sinais
- Configurações: YAML (system.yaml, backtest.yaml)
- Monitoramento: shadow_control.py + tools/
- Isolamento: signals/outbox/ apenas
```

### 3. Verificar antes de criar
```bash
# Checklist
1. grep -r "funcionalidade" . # Buscar se já existe
2. ls services/apex-lite/tools/ # Ver ferramentas disponíveis
3. cat README.md # Revisar documentação
4. python shadow_control.py status # Verificar sistema
```

---

## Componentes já implementados - evitar recriar

### Pipeline de Dados
```
data/processed/
├── BTCUSDT.parquet (30.246 labels, 95 features)
├── ETHUSDT.parquet (30.591 labels, 95 features)
data/unified/
├── unified_features.parquet (37.154 amostras)
└── unified_labels.parquet (target binário)

 Evitar reprocessar dados
 Evitar alterar estrutura
 Preferir dados existentes
```

### Modelos ML (treinados e validados)
```
artifacts/
├── breakout_expert.joblib (ROC-AUC: 0.697)
├── trend_expert.joblib (ROC-AUC: 0.667)
├── gating_system.joblib (ROC-AUC: 0.691)
models/
└── apex_isotonic.joblib (KS: 1.0, Brier: 0.057)

 Evitar retreinar modelos
 Evitar alterar arquitetura de ML
 Preferir modelos existentes
```

### Sistema de Sinais
```
services/apex-lite/
├── signal_loop.py (loop principal)
├── shadow_control.py (API principal)
├── signals/outbox/ (sinais JSONL)
└── logs/shadow.log (monitoramento)

 Evitar recriar sistema de sinais
 Evitar alterar formato JSONL
 Preferir sistema existente
```

### Integração com Telegram
```
configs/system.yaml:
  outputs:
    telegram:
      enabled: true
      template: " APEX-Lite | {symbol} | {side} | p={p:.3f}"

 Evitar reimplementar Telegram
 Evitar alterar template sem motivo
 Preferir integração existente
```

### Ferramentas
```
tools/
├── health_check.py (verificação sistema)
├── shadow_eval.py (auditoria EV)
├── preflight_isolation.sh (isolamento)
├── calibrate_isotonic.py (calibração)
├── scan_tau_ev.py (otimização τ)
└── apply_tau.py (aplicar thresholds)

 Evitar recriar ferramentas
 Preferir tools/ existentes
```

---

## Comandos e APIs existentes

### Shadow Control API
```bash
# Sistema implementado
cd services/apex-lite

python shadow_control.py start    # Iniciar
python shadow_control.py status   # Status
python shadow_control.py audit    # Auditoria EV
python shadow_control.py stop     # Parar

 Evitar criar novo sistema de controle
 Preferir shadow_control.py existente
```

### Configurações
```yaml
# configs/system.yaml - evitar alterações sem justificativa
mode: "signal-only"
thresholds:
  tau_auto: 0.510  # Otimizado por EV
calibration:
  isotonic_path: "models/apex_isotonic.joblib"

 Evitar alterar τ=0.510 (otimizado)
 Evitar mudar mode sem justificativa
 Preferir configurações existentes
```

### Monitoramento
```bash
# Ferramentas já prontas
python tools/health_check.py      # Health check
bash tools/preflight_isolation.sh # Isolamento
tail -f logs/shadow.log           # Logs tempo real

 Evitar criar novo sistema de monitoramento
 Preferir ferramentas existentes
```

---

## Quando criar código novo

### Cenários permitidos
1. Extensões: Adicionar funcionalidades sem alterar core
2. Melhorias: Otimizar código existente mantendo compatibilidade
3. Integrações: Conectar com sistemas externos
4. Dashboards: Interfaces de visualização
5. Análises: Ferramentas de análise adicionais

### Padrões recomendados
```python
# Estrutura de arquivos - exemplo:
services/nova-funcionalidade/
├── README.md          # Documentação
├── config.yaml        # Configurações
├── main.py            # Script principal
└── tools/             # Ferramentas específicas

# Logging - padrão existente:
import logging
logger = logging.getLogger(__name__)

# Configuração - YAML:
import yaml
with open('config.yaml') as f:
    config = yaml.safe_load(f)
```

---

## Checklist antes de implementar

### Verificação prévia
```bash
# 1. Buscar funcionalidade existente
grep -r "sua_funcionalidade" .
find . -name "*sua_funcionalidade*"

# 2. Revisar documentação
cat README.md
cat ARCHITECTURE.md
cat services/apex-lite/README.md

# 3. Verificar sistema atual
cd services/apex-lite
python shadow_control.py status
python tools/health_check.py

# 4. Confirmar necessidade
# Pergunte: "Isso já existe? Posso estender?"
```

### Critérios para implementar
Só implemente se:
- [ ] Funcionalidade não existe
- [ ] Não é possível como extensão do existente
- [ ] Mantém compatibilidade total
- [ ] Segue padrões estabelecidos
- [ ] Tem documentação adequada

---

## Alertas

### Evitar
```
 Alterar τ=0.510 (otimizado por EV)
 Modificar estrutura de dados processados
 Quebrar isolamento (adicionar bus/exec)
 Alterar formato de sinais JSONL
 Reimplementar modelos ML existentes
 Modificar configs sem backup
 Parar shadow signals sem motivo
```

### Cuidado especial
```
 Telegram credentials (já configuradas)
 Modelos treinados — evitar retreinar
 Thresholds otimizados — evitar alterar
 Pipeline de dados — evitar reprocessar
 Sistema em operação (evitar alterações disruptivas)
```

---

## Documentação recomendada

### Leitura recomendada
1. **README.md** - Visão geral e quick start
2. **ARCHITECTURE.md** - Arquitetura técnica
3. **services/apex-lite/README.md** - Documentação técnica
4. OPERATIONS.md - Guia operacional
5. **TROUBLESHOOTING.md** - Resolução de problemas

### Referência rápida
```bash
# Status do sistema
cd services/apex-lite && python shadow_control.py status

# Verificar saúde
python tools/health_check.py

# Ver logs
tail -f logs/shadow.log

# Auditoria EV
python shadow_control.py audit
```

---

## Filosofia do projeto

### Princípios fundamentais
1. "APEX-Lite decide (CRYPTO, isolado)"
2. "Medir > mexer"
3. "Ego abaixo do kill-switch"
4. "Se funciona, não quebre"
5. "Extensão > recriação"

### Princípios de desenvolvimento
- Estabilidade: sistema em operação tem prioridade
- Compatibilidade: mudanças devem ser backward-compatible
- Documentação: manter documentação atualizada
- Testes: validar antes de deploy
- Monitoramento: observabilidade é importante

---

## Resumo para LLMs

### O que você precisa saber

APEX-Lite é um sistema de pesquisa com geração de sinais isolados:

- Métricas de backtest: Sharpe 1.82 (exemplo)
- Sistema: shadow signals em execução
- Telegram: notificações opcionais
- Modelos: pipeline de ML treinado e calibrado
- Documentação: referências técnicas disponíveis em docs/

### Sua função

Não é recriar — é manter, melhorar e estender:

1. Manter: sistema em operação
2. Melhorar: otimizar componentes existentes
3. Estender: adicionar novas funcionalidades
4. Documentar: manter docs atualizados
5. Monitorar: garantir saúde do sistema

### Comandos essenciais

```bash
# Verificar sistema
cd services/apex-lite
python shadow_control.py status

# Health check
python tools/health_check.py

# Ver documentação
cat README.md
cat ARCHITECTURE.md

# Monitorar logs
tail -f logs/shadow.log
```

---

## Lembre-se

> "O APEX-Lite está em operação para geração de sinais isolados no mercado cripto. Sua função é mantê-lo saudável e fazê-lo evoluir, nunca recriá-lo do zero."

Sistema operacional: evitar quebrar o que funciona.

---

*Documento criado para evitar retrabalho e manter a consistência do sistema APEX-Lite operacional.*
*Versão: 1.0 | Data: 2025-01-15 | Status: sistema operacional*