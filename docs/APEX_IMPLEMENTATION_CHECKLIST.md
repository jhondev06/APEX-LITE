## APEX — Checklist de Implementação (D1 MVP + Shadow Live)

Use este checklist para executar o projeto ponta a ponta sem se perder. Marque cada item assim que concluir.

---

### 0) Preparação do ambiente
- [ ] Criar ambiente Python 3.10+ (venv ou Poetry)
```
python -m venv .venv && source .venv/bin/activate
# ou
pip install poetry && poetry init -n && poetry env use 3.10
```
- [ ] Instalar dependências base
```
pip install -U pandas numpy pyarrow pyyaml scikit-learn xgboost lightgbm aiohttp websockets python-dateutil tqdm pyts statsmodels matplotlib seaborn plotly
# opcional para rótulos: mlfinlab
# pip install mlfinlab
```
- [ ] Estrutura de diretórios (se ainda não existir)
```
apex/
  config/
  data/{raw,processed}/
  ingest/
  features/
  models/
  backtest/
  live/
  risk/
  observability/
  scripts/
  tests/
artifacts/
```
- [ ] Criar `apex/config/policy.yaml` e `apex/config/data_paths.yaml` (templates abaixo)
```
# apex/config/policy.yaml (template)
risk:
  max_daily_dd_pct: 3.0
  consecutive_losses_pause: 3
sizing:
  base_risk_pct: 0.25
  vol_target_lookback: 60
  cap_position_usd: 1000
thresholds:
  min_edge_prob: 0.58
cooldowns:
  per_symbol_seconds: 300
ensemble:
  ewa_window_trades: 50
  mini_dd_mute_pct: 2.0
  mini_dd_cooldown_bars: 60
latency:
  e2e_target_ms: 300
```
```
# apex/config/data_paths.yaml (template)
processed_root: data/processed
raw_root: data/raw
symbols: ["BTCUSDT", "ETHUSDT"]
timeframe: "1m"
```

---

### 1) Ingestão (Binance Vision, 1m, 5 anos)
- [ ] Implementar/usar `scripts/build_dataset.py`
```
python scripts/build_dataset.py --symbol BTCUSDT --years 2019-2025
python scripts/build_dataset.py --symbol ETHUSDT --years 2019-2025
```
- [ ] Normalizar schema: ts_open, ts_close, open, high, low, close, volume, n_trades, quote_volume (UTC)
- [ ] Salvar em parquet particionado: `data/processed/{symbol}/year=YYYY/month=MM/*.parquet`
- [ ] Relatório final: contagem de linhas, min/max datas, % buracos/dia
- [ ] Checagens automáticas: duplicatas, nulos < 0,1%, buracos < 0,1%
- [ ] Artefatos: CSV/MD do relatório em `artifacts/ingest/<ts>/`

Troubleshooting rápido:
- Confirme timezone UTC e índice `ts_close` monotônico
- Consolide meses faltantes e reprocessar apenas lacunas

---

### 2) Labels (Triple-Barrier com ATR k× + embargo)
- [ ] Implementar `apex/features/labeler_triple_barrier.py`
  - Cálculo do ATR (padrão 14)
  - Barreira superior/inferior usando `k_target`/`k_stop` × ATR
  - Embargo pós-resultado
  - Evitar look-ahead (usar apenas info ≤ t)
- [ ] Produzir `y_trend` (direção em H) e `y_breakout` (alvo antes do stop)
- [ ] Salvar distribuição de classes por símbolo em `artifacts/labels/<ts>/`
- [ ] Teste isolado rápido (amostra 1.000 linhas) antes do full
```
python - << 'PY'
import pandas as pd
from pathlib import Path
# ajuste para seu módulo
# from apex.features.labeler_triple_barrier import generate_labels

p = Path('data/processed/BTCUSDT.parquet')
df = pd.read_parquet(p).head(1000)
print(df.shape)
# y = generate_labels(df, H=60, k_target=1.2, k_stop=1.0, embargo=1)
# print({k: v.value_counts().to_dict() for k,v in y.items()})
PY
```
- [ ] Performance: processar por chunks com overlap = H (evitar O(n²))
- [ ] Opcional fallback: `mlfinlab` para validar consistência

Sinais de problema comuns:
- Índice datetime não monotônico
- ATR calculado com colunas erradas (use high, low, close)
- Overflow por janela H grande sem chunking

---

### 3) Features (20–40 úteis, alinhadas a t)
- [ ] `apex/features/feature_pipeline.py`
  - Vol/regime: ATR, vol EWMA, squeeze score (BB width / Keltner)
  - Momentum: retornos log (1,5,15,60m), Hurst proxy simples
  - Fluxo: CVD por minuto (se trades disponíveis), whale proxy = volume > Q99
  - Sanidade: winsorizar outliers; padronizar por par/hora do dia
- [ ] Garantir alinhamento X com y e metas H
- [ ] Exportar dicionário de features + correlação (reduzir redundância)
- [ ] Validar shapes/NaN com `tests/test_feature_shapes.py`

---

### 4) Especialistas (Breakout, Trend) + Gate de Anomalia
- [ ] `apex/models/expert_breakout.py` (LightGBM/XGBoost), saída `prob_breakout`
- [ ] `apex/models/expert_trend.py` (LightGBM/linear), saída `prob_trend_up`
- [ ] `apex/models/gate_anomaly.py` (IsolationForest + z-score), saída `anomaly_flag`
- [ ] Calibração (Platt/Isotônica) preparada em `calibration.py` (D2)
- [ ] Script de treino
```
python scripts/train_experts.py --symbols BTCUSDT,ETHUSDT \
  --H 60 --atr_k_target 1.2 --atr_k_stop 1.0
```
- [ ] CV com Purged K-Fold + embargo (sem look-ahead)
- [ ] Artefatos salvos em `artifacts/models/<ts>/`

---

### 5) Ensemble dinâmico (regime + EWA + mute por mini-DD)
- [ ] `apex/models/ensemble_gating.py`
  - Regras de regime: vol alta/baixa, squeeze on/off, sessão por horário
  - Pesos online: Exponential Weights (janela rolante)
  - Mute automático se mini-DD > limiar (reativar por cooldown)
  - Threshold dinâmico por custo/vol
- [ ] Teste unitário do mute/EWA

---

### 6) Backtest evento-dirigido
- [ ] `apex/backtest/event_backtester.py`
  - Custos: maker/taker, slippage bp, latência fixa
  - Position sizing: ∝ confiança / vol, com cap por risco/dia
  - Cooldown entre sinais por ativo/tipo
- [ ] Métricas em `apex/backtest/metrics.py`: retorno líquido, PF, Sharpe, DD, turnover, tempo em posição
- [ ] Relatório OOS e gráficos simples em `artifacts/backtest/<ts>/`
```
python scripts/run_backtest.py --symbols BTCUSDT,ETHUSDT \
  --start 2023-01-01 --end 2024-12-31 \
  --costs maker=0.0002 taker=0.0004 --slippage_bp 1
```
- [ ] Alvos OOS D1: PF ≥ 1.4, Sharpe ≥ 1.5, DD ≤ 8%

---

### 7) Shadow live (tempo real)
- [ ] `apex/live/ws_stream.py`: WebSocket 1m (kline + trades), heartbeat, reconexão, re-sync, buffer 60s
- [ ] `apex/live/feature_service.py`: recomputa features incrementais (1–5m)
- [ ] `apex/live/inference_service.py`: roda especialistas, ensemble/gating, publica sinal
- [ ] `apex/live/signal_bus.py`: stdout + `signals.ndjson`, cooldown por tipo/ativo
- [ ] Medir latência E2E e logar (< 300 ms)
```
python scripts/run_shadow_live.py --symbols BTCUSDT,ETHUSDT --ws_refresh 60
```

---

### 8) Risco & Governança
- [ ] `apex/risk/killswitch.py`: 3 perdas seguidas OU DD diário ≥ X% ⇒ pausa 24h
- [ ] `policy.yaml` carregada em serviços e respeitada
- [ ] Teste de caos: simular 3 perdas e DD diário para acionar pausa

---

### 9) Observabilidade
- [ ] `apex/observability/logging_setup.py`: logs JSON estruturados (ts, ativo, hash features, scores especialistas, pesos ensemble, decisão, custos, pnl ex-ante/ex-post)
- [ ] `apex/observability/dashboards_min.py`: CSV diário + painel mínimo (opcional streamlit) com Sharpe rolling, taxa de acerto 7/30d, drift (KS/PSI), latência

---

### 10) Testes
- [ ] `tests/test_data_validations.py`: buracos, duplicatas, ranges
- [ ] `tests/test_feature_shapes.py`: shapes/NaN/inferência incremental
- [ ] `tests/test_backtest_sanity.py`: sinais > 0, custos aplicados, sem look-ahead
```
pytest -q
```

---

### 11) Critérios de Aceitação (marcar ao final)
- [ ] Dataset 1m BTC/ETH (5 anos) válido (linhas, datas, buracos < 0,1%).
- [ ] Labels triple-barrier sem vazamento; distribuição documentada.
- [ ] ~20–40 features úteis; dicionário e correlação redundante reduzida.
- [ ] 2 especialistas treinados + gate de anomalia operativo.
- [ ] Ensemble com EWA + mute por mini-DD funcionando (teste unitário).
- [ ] Backtest OOS com PF ≥ 1.4, Sharpe ≥ 1.5, DD ≤ 8%.
- [ ] Shadow live publicando sinais com latência < 300 ms.
- [ ] `policy.yaml` aplicada; killswitch acionável (teste de caos).
- [ ] Logs estruturados + CSV diário + mini-dashboard gerado.

---

### 12) Foco imediato (estado atual APEX-Lite)
- [ ] Destravar Labeler Triple-Barrier
  - Verificar índice datetime monotônico e tipos
  - Confirmar `calculate_atr(high, low, close, window=14)`
  - Processar por chunks (50k) com overlap = H
  - Teste isolado com 1.000 linhas antes do full
- [ ] Se necessário, fallback `mlfinlab` para validação cruzada

Comandos úteis (debug rápido):
```
python -c "import logging; logging.basicConfig(level=logging.DEBUG); import process_features_labels_optimized"
python -c "from apex_lite.utils.config import load_config; print(load_config())"
python -c "from apex_lite.features.labeling import TripleBarrierLabeling; print('TripleBarrierLabeling OK')"
```

---

### 13) Artefatos e versionamento
- [ ] Salvar modelos, métricas, relatórios em `artifacts/<area>/<ts>/`
- [ ] Exportar relatório OOS (MD/HTML) com métricas e gráficos simples
- [ ] Versionar configs e números de sementes aleatórias

---

Checklist pronto. Siga na ordem e marque cada etapa. Quando a seção 12 estiver concluída (labeler destravado), seguir com treino, backtest e shadow live. Boa! 
