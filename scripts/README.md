# Scripts - APEX-Lite Project

Esta pasta contém todos os scripts utilitários e de desenvolvimento do projeto APEX-Lite, organizados para facilitar a manutenção e compreensão.

## Estrutura dos Scripts

### Scripts de Desenvolvimento e Debug

#### `create_valid_preds.py`
**Propósito**: Criação de predições válidas para testes
- Gera predições sintéticas para validação
- Usado em testes de pipeline
- Formato compatível com o sistema principal

#### `debug_labeling.py`
**Propósito**: Debug do sistema de rotulagem
- Diagnóstica problemas na geração de labels
- Valida estrutura de dados de entrada
- Identifica inconsistências nos dados

#### `debug_labels.py`
**Propósito**: Debug básico de labels
- Verificação rápida de labels gerados
- Validação de formato e estrutura
- Análise de distribuição de classes

#### `debug_labels_structure.py`
**Propósito**: Debug avançado da estrutura de labels
- Análise detalhada da estrutura de dados
- Validação de integridade temporal
- Verificação de alinhamento com features

### Scripts de Processamento

#### `process_features_labels.py`
**Propósito**: Processamento básico de features e labels
- Versão inicial do processamento
- Pipeline básico de transformação
- Base para versões otimizadas

#### `process_features_labels_final.py`
**Propósito**: Versão final do processamento
- Pipeline completo e otimizado
- Inclui todas as validações
- Versão estável para produção

#### `process_features_labels_fixed.py`
**Propósito**: Versão corrigida com bugs resolvidos
- Correções de problemas identificados
- Melhorias de performance
- Tratamento de edge cases

#### `process_features_labels_optimized.py`
**Propósito**: Versão otimizada para performance
- Algoritmos otimizados
- Uso eficiente de memória
- Processamento paralelo

#### `process_features_labels_simple.py`
**Propósito**: Versão simplificada para testes
- Pipeline minimalista
- Fácil debug e manutenção
- Ideal para desenvolvimento

#### `process_features_labels_ultimate.py`
**Propósito**: Versão definitiva com todas as funcionalidades
- Combina todas as melhorias
- Pipeline completo e robusto
- Versão de referência

### Scripts de Execução Principal

#### `main.py`
**Propósito**: Script principal de execução
- Ponto de entrada do sistema
- Orquestra todos os componentes
- Interface principal para usuários

#### `example_usage.py`
**Propósito**: Exemplos de uso do sistema
- Demonstra funcionalidades principais
- Casos de uso comuns
- Documentação prática

#### `run_apex_lite_pipeline.py`
**Propósito**: Execução do pipeline completo
- Pipeline end-to-end
- Processamento automatizado
- Monitoramento integrado

#### `run_backtest.py`
**Propósito**: Execução de backtests
- Testes históricos de estratégias
- Análise de performance
- Geração de métricas

### Scripts de Dados e Modelos

#### `start_data_ingestion.py`
**Propósito**: Inicialização da ingestão de dados
- Configuração de fontes de dados
- Início do pipeline de dados
- Validação de conectividade

#### `train_models.py`
**Propósito**: Treinamento de modelos ML
- Pipeline de treinamento
- Validação cruzada
- Salvamento de modelos

### Scripts de Teste e Validação

#### `test_system.py`
**Propósito**: Testes do sistema completo
- Testes de integração
- Validação de componentes
- Smoke tests

#### `fix_embargo_error.py`
**Propósito**: Correção de erros de embargo
- Resolve problemas de data leakage
- Ajusta períodos de embargo
- Valida integridade temporal

## Como Usar os Scripts

### Para Desenvolvimento:
```bash
# Debug básico
python scripts/debug_labels.py

# Processamento completo
python scripts/process_features_labels_ultimate.py

# Treinamento de modelos
python scripts/train_models.py
```

### Para Testes:
```bash
# Teste completo do sistema
python scripts/test_system.py

# Backtest de estratégias
python scripts/run_backtest.py

# Validação de predições
python scripts/create_valid_preds.py
```

### Para Produção:
```bash
# Execução principal
python scripts/main.py

# Pipeline completo
python scripts/run_apex_lite_pipeline.py

# Ingestão de dados
python scripts/start_data_ingestion.py
```

## Dependências

Todos os scripts dependem do ambiente APEX-Lite:
- Python 3.8+
- Bibliotecas listadas em `requirements.txt`
- Configurações em `config.yaml`
- Estrutura de dados em `data/`

## Notas Importantes

1. **Ordem de Execução**: Alguns scripts têm dependências entre si
2. **Configuração**: Verifique `config.yaml` antes da execução
3. **Dados**: Certifique-se de que os dados estão disponíveis
4. **Logs**: Monitore os logs durante a execução
5. **Backup**: Faça backup antes de executar scripts de modificação

## Manutenção

- Mantenha apenas versões necessárias
- Documente mudanças significativas
- Teste scripts após modificações
- Atualize este README quando necessário

---

**Status**: Scripts Organizados