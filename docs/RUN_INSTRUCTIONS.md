# RUN INSTRUCTIONS - APEX-Lite Project

Guia de execução do projeto APEX-Lite.

Use os scripts oficiais e a documentação do serviço (services/apex-lite). Evite criar runners alternativos sem necessidade técnica e sem validação prévia.

##  COMANDOS OFICIAIS DE EXECUÇÃO

### Sistema Principal (Shadow Signals)
```bash
# Navegar para o diretório do serviço
cd services/apex-lite

# Verificar status do sistema
python shadow_control.py status

# Iniciar o sistema (se não estiver rodando)
python shadow_control.py start

# Parar o sistema
python shadow_control.py stop

# Reiniciar o sistema
python shadow_control.py restart

# Auditoria completa
python shadow_control.py audit
```

### Monitoramento em Tempo Real
```bash
# Ver logs em tempo real
tail -f logs/shadow.log

# Verificar sinais gerados
ls -la signals/outbox/

# Ver últimos sinais
ls -t signals/outbox/*.jsonl | head -5

# Health check
python health_check.py
```

##  ESTRUTURA DO PROJETO

```
APEX/
├── README.md                    # Documentação principal
├── services/apex-lite/          # Sistema principal
│   ├── shadow_control.py        # Controlador principal
│   ├── signal_loop.py           # Loop de geração de sinais
│   ├── logs/                    # Logs do sistema
│   ├── signals/                 # Sinais gerados
│   └── configs/                 # Configurações
├── apex_lite/                   # Código base do sistema
├── AGENTS/                      # Documentação para LLMs
├── docs/                        # Documentação geral
├── scripts/                     # Scripts de desenvolvimento
└── artifacts/                   # Modelos treinados
```

##  COMANDOS VÁLIDOS E SEUS PROPÓSITOS

| Comando | Propósito | Localização |
|---------|-----------|-------------|
| `shadow_control.py status` | Verificar se o sistema está rodando | `services/apex-lite/` |
| `shadow_control.py start` | Iniciar geração de sinais | `services/apex-lite/` |
| `shadow_control.py stop` | Parar o sistema | `services/apex-lite/` |
| `shadow_control.py audit` | Auditoria completa do sistema | `services/apex-lite/` |
| `tail -f logs/shadow.log` | Ver logs em tempo real | `services/apex-lite/` |
| `health_check.py` | Verificar saúde do sistema | `services/apex-lite/` |

## Boas práticas

###  NUNCA Invente Estes Comandos:
- `npm start` ou `npm run dev` (Este NÃO é um projeto Node.js)
- `python main.py` (Não existe main.py principal)
- `python run.py` (Use shadow_control.py)
- `python app.py` (Não é uma aplicação web)
- `docker run` (Não usa Docker)
- `make run` (Não tem Makefile)

###  NUNCA Crie Novos Scripts:
- Não crie novos runners
- Não crie novos arquivos de execução
- Não modifique shadow_control.py
- Não altere o threshold τ=0.510

###  NUNCA Reimplemente:
- Sistema de sinais (já existe)
- Integração Telegram (já funciona)
- Modelos ML (já treinados)
- Pipeline de dados (já implementado)

##  VERIFICAÇÃO DE STATUS

### Como Saber se Está Funcionando:
```bash
# 1. Verificar processo ativo
python shadow_control.py status
# Deve mostrar: "Shadow Signals: ATIVO (PID: XXXX)"

# 2. Verificar logs recentes
tail -n 20 logs/shadow.log
# Deve mostrar atividade recente

# 3. Verificar sinais gerados
ls -la signals/outbox/
# Deve ter arquivos .jsonl recentes

# 4. Verificar Telegram
# Deve estar enviando mensagens automaticamente
```

##  TROUBLESHOOTING BÁSICO

### Sistema Não Inicia:
```bash
# 1. Verificar se já está rodando
python shadow_control.py status

# 2. Se não estiver, iniciar
python shadow_control.py start

# 3. Verificar logs de erro
tail -n 50 logs/shadow.log
```

### Sem Sinais Gerados:
```bash
# 1. Verificar se o loop está ativo
ps aux | grep signal_loop

# 2. Verificar configurações
cat configs/system.yaml

# 3. Reiniciar se necessário
python shadow_control.py restart
```

### Telegram Não Funciona:
```bash
# 1. Testar conexão
python smoke_test_telegram.py

# 2. Verificar token no config
# (Não mostrar o token nos logs)
```

##  MÉTRICAS ATUAIS (Referência)

- **Status**: processo ativo de geração de sinais (shadow)
- **Threshold**: τ = 0.510 (OTIMIZADO - NÃO ALTERAR)
- **Sharpe Ratio**: 1.82
- **Profit Factor**: 1.65
- **Win Rate**: 54.7%
- **Intervalo**: 5 minutos
- **Assets**: BTCUSDT, ETHUSDT
- **Sessões**: LON/NY

##  COMANDOS DE NAVEGAÇÃO RÁPIDA

```bash
# Ir para o sistema principal
cd services/apex-lite

# Ver documentação LLM
cd AGENTS && ls *.md

# Ver documentação geral
cd docs && ls *.md

# Ver scripts de desenvolvimento
cd scripts && ls *.py
```

##  RESUMO PARA LLMs

1. **Sistema está PRONTO e FUNCIONANDO**
2. **Use APENAS shadow_control.py para controlar**
3. **Localização: services/apex-lite/**
4. **NÃO invente novos comandos ou runners**
5. **NÃO reimplemente funcionalidades existentes**
6. **Consulte AGENTS/ para diretrizes detalhadas**

---

> Lembre-se: este é um sistema de pesquisa para geração de sinais quantitativos isolados.
> Mudanças não autorizadas podem comprometer a operação.
> 
> Regra de ouro: se não tiver certeza, consulte a documentação em docs/AGENTS/ primeiro.