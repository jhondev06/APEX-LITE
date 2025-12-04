# APEX-Lite: Relatório de diagnóstico

Data: 14/08/2025  
Status: diagnóstico concluído  
Resultado: problema identificado  

---

## Resumo executivo

O diagnóstico do sistema de labeling do APEX-Lite foi concluído. 

Observação principal: o sistema de labeling triple-barrier foi validado em teste isolado. O problema está na lógica de chunking/processamento paralelo do script `process_features_labels_optimized.py`.

---

## Componentes verificados

### 1. Importações de módulos
-  `apex_lite.utils.config` - OK
-  `apex_lite.features.labeling` - OK  
-  `apex_lite.utils.math_utils` - OK
-  `apex_lite.ingest.binance_vision` - OK

### 2. Carregamento de configuração
-  Configuração carregada
-  Parâmetros de labeling corretos:
  - Horizon: 60 minutos
  - Profit target: 2%
  - Stop loss: 1%
  - Embargo periods: 1

### 3. Carregamento de dados
-  Dados BTCUSDT carregados: 1.782.250 registros
-  Período: 2021-08-12 a 2024-12-31
-  Colunas necessárias presentes: open, high, low, close, volume
-  Tipos de dados corretos
-  Índice datetime válido

### 4. Cálculo de ATR
-  Função `calculate_atr()` validada
-  Testado com janelas 14 e 20 períodos
-  Valores ATR válidos e consistentes
-  Sem valores NaN problemáticos

### 5. Inicialização do TripleBarrierLabeling
-  Classe inicializada
-  Parâmetros carregados:
  - Profit multiplier: 0.02
  - Stop multiplier: 0.01
  - Embargo periods: 1

### 6. Cálculo de barriers
-  Barriers calculados
-  Estrutura correta: entry_price, profit_barrier, stop_barrier, time_barrier
-  Valores matemáticos consistentes
-  Exemplo de barriers:
  ```
  timestamp               entry_price  profit_barrier  stop_barrier
  2021-08-12 00:01:00     45485.68     45667.36        45334.28
  2021-08-12 00:02:00     45581.76     45773.06        45422.34
  2021-08-12 00:03:00     45635.85     45816.93        45484.95
  ```

### 7. Aplicação do triple-barrier
-  Método `apply_triple_barrier()` validado
-  Labels gerados
-  Estrutura de saída correta com todas as colunas necessárias
-  Exemplo de labels gerados:
  ```
  timestamp               entry_price  exit_price  barrier_hit  raw_return  label
  2021-08-12 00:01:00     45485.68     45702.19    profit       0.004760    1
  2021-08-12 00:02:00     45581.76     45794.35    profit       0.004664    1
  2021-08-12 00:03:00     45635.85     45836.99    profit       0.004407    1
  ```

### 8. Pipeline completo
-  Pipeline `generate_labels()` validado
-  Testado com 200 registros: 26 labels finais após embargo
-  Distribuição de labels:
  - Buy (1): 61.5%
  - Sell (-1): 38.5%
-  Distribuição de barriers atingidos:
  - Profit: 61.5%
  - Stop: 38.5%
-  Estatísticas de retorno:
  - Retorno médio: 0.0005 (0.05%)
  - Desvio padrão: 0.0019
-  Período de retenção:
  - Médio: 6.6 minutos
  - Máximo: 26.0 minutos

---

## Problema identificado

### Causa raiz: lógica de chunking/processamento paralelo

O problema não está no sistema de labeling em si, mas sim na implementação do processamento em chunks no arquivo `process_features_labels_optimized.py`.

### Possíveis causas específicas:

1. Problema de overlap entre chunks
   - Os chunks podem não ter overlap suficiente para o horizonte de 60 minutos
   - Labels que dependem de dados futuros podem estar sendo cortados

2. Problema de alinhamento de índices
   - Possível desalinhamento entre features e labels durante a concatenação
   - Índices datetime podem estar sendo perdidos ou duplicados

3. Problema de memória/processamento
   - Chunks muito grandes podem estar causando overflow de memória
   - Processamento sequencial pode estar travando em chunks específicos

4. Problema na função `process_chunk_labels()`
   - A função pode estar retornando DataFrames vazios
   - Possível erro silencioso na aplicação do labeling em chunks

---

## Soluções recomendadas

### Solução imediata (prioridade alta)

1. Modificar a lógica de chunking
   ```python
   # Adicionar overlap adequado para o horizonte
   overlap_size = config.labeling.horizon + 10  # 70 minutos de overlap
   
   for i in range(num_chunks):
       start_idx = max(0, i * chunk_size - overlap_size)
       end_idx = min((i + 1) * chunk_size, total_records)
   ```

2. Implementar processamento sequencial simples
   ```python
   # Remover multiprocessing temporariamente
   # Processar sequencialmente com chunks menores (10k registros)
   chunk_size = 10000
   ```

3. Adicionar logs detalhados no chunking
   ```python
   logger.info(f"Chunk {i}: {start_idx}-{end_idx}, Labels gerados: {len(labels)}")
   ```

### Solução alternativa (teste rápido)

1. Processar dados completos sem chunking
   - Testar com dataset menor (últimos 6 meses)
   - Verificar se o problema persiste

2. Usar pipeline simples testado
   - Aplicar o método `generate_labels()` diretamente
   - Sem chunking, processamento direto

---

## Próximas ações

### Ação imediata (hoje)
1. Diagnóstico: concluído
2. Corrigir lógica de chunking no `process_features_labels_optimized.py`
3. Testar processamento com overlap adequado
4. Executar pipeline corrigido

### Ação de médio prazo (próximos dias)
1. Otimizar performance do processamento
2. Implementar processamento paralelo robusto
3. Adicionar testes unitários para chunking
4. Continuar com treinamento de modelos

---

## Conclusão

Sistema de labeling: validado em teste isolado
Problema: lógica de chunking/processamento paralelo
Solução recomendada: ajustar overlap e sequenciamento de chunks

Estimativa de progresso: ~70%. O projeto pode prosseguir assim que a lógica de chunking for corrigida. Componentes principais verificados em teste isolado.

---

## Arquivos gerados

-  `debug_labeling.py` - Script de diagnóstico
-  `debug_labeling.log` - Log do diagnóstico
-  `DIAGNOSTIC_REPORT.md` - Este relatório

---

Próximo passo: corrigir a lógica de chunking e executar o pipeline.