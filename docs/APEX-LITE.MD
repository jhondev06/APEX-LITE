2) Plano APEX-Lite (sem gordura, 1 dia)
Objetivo
Rodar um pipeline fim-a-fim: dados 1m → features base → 2 especialistas (Breakout/Trend) → regra de gating simples → backtest com custos → shadow live → execução via CCXT (ou paper) + Telegram (opcional).

Escopo do Dia 1
Dados

BTCUSDT e ETHUSDT 1m (3 a 5 anos) do Binance Vision.

Limpeza básica: timezone UTC, sem duplicatas, nulos < 0,1%.

Rótulos

Triple-barrier com ATR k× (ex.: alvo 1.2×, stop 1.0×), H=60m, embargo.

Features (20–30)

Vol/regime: ATR, vol EWMA, squeeze score (BB/Keltner).

Momentum: retornos (1,5,15,60m), Hurst proxy simples.

Fluxo (opcional D1): whale proxy = quantil 99 do volume por janela (sem order book).

Padronização por par/hora, winsorizar outliers.

Modelos (2)

Breakout (GBM) focado em squeeze/momentum.

Trend (GBM/linear) focado em momentum/regime.

Gating simples (regra)

Se anomalia(z-score) > limiar ⇒ não sinal.

Senão, se p_breakout > τ_b ⇒ sinal Breakout;

Senão, se p_trend > τ_t ⇒ sinal Trend.

Backtest evento-dirigido

Custos fixos (fee maker/taker médios + slippage simples).

Sizing: risco fixo por trade (ex.: 0,25%) ajustado por vol; cooldown entre sinais (ex.: 5 min).

Métricas-alvo (OOS D1): PF ≥ 1.4, Sharpe ≥ 1.5, DD ≤ 8%.

Shadow live + Execução

WS 1m (kline) → recomputa features a cada 1–5 min → gera sinal.

Signal Bus grava signals.ndjson.

Executor adapter selecionável por config:

adapter = "paper" | "ccxt".

Telegram Bot assina o Bus e notifica cada evento (com botões).

Kill-switch: 3 perdas seguidas ou DD diário X% ⇒ pausa automática + alerta no Telegram.

Entregáveis do Dia 1
Dataset limpo + dicionário de features.

Rótulos triple-barrier prontos.

2 modelos treinados + thresholds τ_b/τ_t calibrados por custo.

Backtest OOS (relatório simples).

Shadow live publicando sinais.

Executor ligado em 1 destino (sugestão: Binance testnet via CCXT).

Bot do Telegram enviando sinais + comandos /pause /panic /status.

Roadmap curtíssimo (D2–D3, só o que sobe PnL)
Calibração (Platt/Isotônica) das probabilidades.

Pesos dinâmicos (EWA) por regime (substitui parte da regra fixa).

Whale detection mais formal (Q99 + micro-janela) e basis Binance×Bybit (se ingestão permitir).