Perfeito. Cole este prompt único no Claude e execute conforme necessário. Está conciso, direto e com critérios de aceitação — inicia a codificação do APEX para D1.

---

# Prompt único — projeto APEX (cole no Claude)

Você é meu engenheiro principal. Objetivo: gerar código de produção (Python) para o APEX, uma IA que detecta tendências, rompimentos e anomalias em cripto, com ensemble dinâmico e operação event-driven. Entrega prevista em 1 dia (MVP funcional + shadow live).
Não requer confirmação; proceder conforme especificações.

## Decisões fixadas

* Dados históricos: 5 anos, 1m (Binance Vision), pares BTCUSDT e ETHUSDT (spot).
* Tempo real: WebSocket 1m (kline/trades) da Binance; buffer 60s.
* Horizonte de label (H): 60 minutos (parametrizado para 30/120m).
* Especialistas D1: Breakout (opera), Trend (opera), Anomaly (gate, não abre posição).
* Ensemble: pesos dinâmicos por regime + Exponential Weights (EWA) recente.
* Backtest: evento-dirigido, com triple-barrier (alvo/stop via ATR k× + embargo).
* Métricas alvo OOS (D1): Profit Factor ≥ 1.4, Sharpe ≥ 1.5, DD ≤ 8%, latência E2E < 300 ms.

## O que construir (arquivos e pastas)

Estruture como repositório Python com **Poetry** (ou venv + requirements.txt). Saída final deve conter:

```
apex/
  __init__.py
  config/
    policy.yaml                 # política de risco/limites/sizing/cooldowns
    data_paths.yaml             # caminhos locais p/ datasets históricos
  data/
    raw/                        # dumps brutos
    processed/                  # parquet/feather por ano/mês
  ingest/
    binance_vision_downloader.py
    schema.py
  features/
    labeler_triple_barrier.py
    feature_pipeline.py
  models/
    expert_breakout.py
    expert_trend.py
    gate_anomaly.py
    ensemble_gating.py          # pesos por regime + EWA + mute auto por mini-DD
    calibration.py              # Platt/Isotônica (deixe pronto p/ D2)
  backtest/
    event_backtester.py
    metrics.py
  live/
    ws_stream.py                # WebSocket 1m (kline + trades), buffer & reconexão
    feature_service.py
    inference_service.py
    signal_bus.py               # publica sinais (stdout + arquivo .ndjson)
  risk/
    killswitch.py               # 3 perdas seguidas OU DD diário ⇒ pausa 24h
  observability/
    logging_setup.py
    dashboards_min.py           # gera CSV + dashboard mínimo (streamlit opcional)
  scripts/
    build_dataset.py            # baixa 5 anos 1m, valida e normaliza
    train_experts.py
    run_backtest.py
    run_shadow_live.py
  tests/
    test_data_validations.py
    test_feature_shapes.py
    test_backtest_sanity.py
README.md
pyproject.toml (ou requirements.txt)
```

## Requisitos funcionais

1. Ingestão histórica (Binance Vision)

   * Download 5 anos 1m de BTCUSDT e ETHUSDT (mensal), concatena, valida duplicatas/nulos (<0,1%), normaliza timezone (UTC) e schema:
     `ts_open, ts_close, open, high, low, close, volume, n_trades, quote_volume`.
   * Salve em parquet particionado por ano/mês: `data/processed/{symbol}/year=YYYY/month=MM/*.parquet`.
   * Relatório final: contagem de linhas, datas mín/max, % buracos por dia.

2. Rótulos (labeler_triple_barrier.py)

   * Triple-barrier com ATR k× (param: k\_target, k\_stop) e embargo pós-evento.
   * Gere labels para Trend (direção em H) e Breakout (alvo batido antes do stop).
   * Sem vazamento: usar somente info ≤ t; retornos log; salve distribuição das classes.

3. Features (feature_pipeline.py) — manter 20–40 features úteis:

   * Volatilidade/Regime: ATR, vol EWMA, squeeze score (BB width / Keltner).
   * Momentum: retornos log (1,5,15,60m), Hurst proxy simples.
   * Fluxo: CVD por minuto a partir de trades; “whale proxy” = volume > Q99 na janela.
   * Sanidade: winsorizar outliers; padronizar por par/hora do dia.
   * Saída: dataframe alinhado (X, y\_trend, y\_breakout, metas H), índices por timestamp.

4. Especialistas

   * expert_breakout.py: modelo árvore de gradiente (LightGBM ou XGBoost) focado em squeeze + spikes de fluxo; saída prob_breakout calibrável.
   * expert_trend.py: árvore leve (LightGBM) ou linear regularizado; saída prob_trend_up calibrável.
   * gate_anomaly.py: IsolationForest + z-score de resíduos; saída `anomaly_flag ∈ {0,1}`.

5. Ensemble dinâmico (ensemble_gating.py)

   * Gating por regime: derivar “vol alta/baixa”, “squeeze on/off”, horário (sessões).
   * Pesos online (EWA) atualizados por perda/retorno recente (janela rolante).
   * Mute automático de especialista se mini-DD > limiar por M janelas (reativar por cooldown).
   * Combinar para produzir score final e tipo do sinal (Breakout/Trend) + confiança.

6. Backtest evento-dirigido (event_backtester.py)

   * Considerar custos: fee maker/taker médios, slippage simples, latência fixa.
   * Threshold dinâmico por custo/vol (só sinal se `p_edge > p*`).
   * Position sizing: tamanho ∝ (confiança / vol atual) com cap por risco/dia.
   * Métricas: retorno líquido, PF, Sharpe, DD, turnover, tempo em posição.
   * Exporte relatório OOS (2019–2021 treino; 2022 val; 2023–2024 teste; 2025 YTD out-of-sample).

7. Shadow live (tempo real)

   * ws_stream.py: WebSocket 1m (kline + trades), heartbeat, reconexão, re-sync, buffer de 60s.
   * feature_service.py: recomputa features incrementais a cada 1–5m.
   * inference_service.py: roda especialistas, gating/ensemble, publica sinal (tipo, score, confiança, H, regime).
   * signal_bus.py: stdout + arquivo `signals.ndjson` e cooldown (p.ex. 1 sinal/5min por tipo/ativo).
   * Latência E2E medida e logada (< 300 ms objetivo).

8. **Risco & Governança**

   * **policy.yaml** com: thresholds, sizing curve, cooldowns, limites por dia/ativo, limites de DD diário.
   * **killswitch.py**: se 3 perdas seguidas **ou** DD diário ≥ X% ⇒ **pausa 24h** (não operar).
   * Tudo versionado e carregado nos serviços.

9. **Observabilidade**

   * **logging\_setup.py**: logs estruturados (JSON) com: ts, ativo, hash de features, especialista→score, pesos do ensemble, decisão, custos, pnl ex-ante/ex-post.
   * **dashboards\_min.py**: gera CSV diário + painel mínimo (streamlit opcional) com **Sharpe rolling, taxa de acerto 7/30d, drift (KS/PSI), latência**.

10. **Testes**

* `test_data_validations.py`: buracos, duplicatas, ranges.
* `test_feature_shapes.py`: shapes/NaN/inferência incremental.
* `test_backtest_sanity.py`: sinais > 0, custos aplicados, sem look-ahead.

## Critérios de aceitação (checklist que você deve validar e imprimir no final)

* [ ] Dataset 1m BTC/ETH (5 anos) **válido** (linhas, datas, buracos < 0,1%).
* [ ] Labels triple-barrier sem vazamento; distribuição documentada.
* [ ] \~20–40 features úteis; dicionário de features e correlação redundante reduzida.
* [ ] 2 especialistas treinados + gate de anomalia operativo.
* [ ] Ensemble com EWA + mute por mini-DD funcionando (teste unitário).
* [ ] Backtest OOS com **PF ≥ 1.4, Sharpe ≥ 1.5, DD ≤ 8%**.
* [ ] Shadow live publicando sinais (tipo, score, H, confiança, regime) com **latência < 300 ms**.
* [ ] **policy.yaml** aplicada nos serviços; **killswitch** acionável (teste de caos).
* [ ] Logs estruturados + CSV diário + mini-dashboard gerado.

## Regras técnicas e de qualidade

* Python 3.10+. Use `pandas`, `numpy`, `lightgbm`/`xgboost`, `scikit-learn`, `websockets`/`aiohttp`, `pyyaml`, `pyarrow`.
* Salve artefatos (modelos, métricas, relatórios) em `artifacts/` com carimbo de tempo.
* Evite funções gigantes: **pequenas e puras**, com docstrings e tipagem.
* **Sem hardcode de segredo**. Tudo via config.
* **Sem backtest com look-ahead**. Use **Purged K-Fold + embargo**.
* Geração de relatórios em Markdown/HTML no `artifacts/` (métricas + gráficos simples).

## Comandos esperados (scripts/)

Implemente esses scripts de CLI (aceitando parâmetros):

* `python scripts/build_dataset.py --symbol BTCUSDT --years 2019-2025`
* `python scripts/train_experts.py --symbols BTCUSDT,ETHUSDT --H 60 --atr_k_target 1.2 --atr_k_stop 1.0`
* `python scripts/run_backtest.py --symbols BTCUSDT,ETHUSDT --start 2023-01-01 --end 2024-12-31 --costs maker=0.0002 taker=0.0004 --slippage_bp 1`
* `python scripts/run_shadow_live.py --symbols BTCUSDT,ETHUSDT --ws_refresh 60`

## Política de risco (policy.yaml — estrutura)

```yaml
risk:
  max_daily_dd_pct: 3.0
  consecutive_losses_pause: 3
sizing:
  base_risk_pct: 0.25          # risco por trade
  vol_target_lookback: 60
  cap_position_usd: 1000
thresholds:
  min_edge_prob: 0.58          # ajustado por custos/vol
cooldowns:
  per_symbol_seconds: 300
ensemble:
  ewa_window_trades: 50
  mini_dd_mute_pct: 2.0
  mini_dd_cooldown_bars: 60
latency:
  e2e_target_ms: 300
```

## O que **não** fazer

* Não usar **high/low futuros** para rotular sem barreiras (vazamento).
* Não treinar “mega-modelo” único — manter **especialistas + gating**.
* Não ignorar **custos/slippage/funding** no backtest (funding pode entrar no D2).
* Não permitir operação sem **cooldown** e **killswitch**.

## Entregáveis finais

1. Repositório completo conforme layout, com **código funcional**.
2. Relatório OOS com métricas (PF/Sharpe/DD/turnover/tempo em posição) e gráficos simples.
3. Script `run_shadow_live.py` rodando e imprimindo sinais com latência medida.
4. `policy.yaml` e `data_paths.yaml` prontos, mais **ata curta** com Go/No-Go.

**Execute agora.** Gere o repositório, os scripts e um README com instruções de uso. Não pergunte nada — entregue.

---

se quiser, eu já gero uma versão **.md** desse prompt pra tu colar no Obsidian depois.
