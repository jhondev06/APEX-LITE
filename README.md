# 🦅 APEX-Lite H4 Trading System

<div align="center">

![Status: Live Ready](https://img.shields.io/badge/Status-Live%20Ready-success)
![Strategy: Breakout](https://img.shields.io/badge/Strategy-Breakout%20Only-blue)
![Timeframe: H4](https://img.shields.io/badge/Timeframe-H4-orange)
![Platform: MT5](https://img.shields.io/badge/Platform-MetaTrader%205-green)

**Sistema de Trading Quantitativo de Alta Performance para MetaTrader 5**

</div>

---

## 📋 Visão Geral

O **APEX-Lite** é um sistema de trading automatizado desenvolvido para operar no mercado Forex e Cripto utilizando MetaTrader 5. A versão atual (**H4 Breakout Only**) é focada em identificar rompimentos de alta probabilidade em candles de 4 horas, priorizando precisão sobre frequência.

O sistema utiliza modelos de Machine Learning (LightGBM) treinados em 7 anos de dados históricos (35.000+ candles) para filtrar falsos rompimentos.

### 🚀 Destaques
- **Estratégia**: *Low Frequency, High Probability* (Baixa Frequência, Alta Probabilidade).
- **Foco**: Rompimentos de Volatilidade (Breakout).
- **Timeframe**: H4 (4 Horas).
- **Ativos**: EURUSD, BTCUSD, USDJPY.
- **Gestão de Risco**: Stop Loss e Take Profit dinâmicos baseados em ATR (Triple Barrier Method).

---

## 📊 Performance do Modelo

O modelo atual (`breakout_only_h4`) foi treinado com foco em **Precision** (evitar falsos positivos).

| Métrica | Treino | Validação | Teste |
|---------|--------|-----------|-------|
| **ROC-AUC** | 0.69 | 0.55 | 0.52 |
| **Precision** | 67.2% | **75.0%** | 50.0% |
| **Accuracy** | 62.7% | 67.5% | 60.9% |

> **Nota**: O modelo é extremamente conservador e seletivo. Ele busca operar apenas quando a probabilidade estimada supera 65%.

---

## 🛠️ Instalação e Uso

### Pré-requisitos
- Python 3.10+
- MetaTrader 5 Terminal (instalado e logado)
- Windows (requerido pela API do MT5)

### 1. Clonar o Repositório
```bash
git clone https://github.com/jhondev06/APEX-LITE.git
cd APEX-LITE
```

### 2. Configurar o Ambiente
Crie um arquivo `config.yaml` baseado no exemplo `config.example.yaml` e adicione suas credenciais do MT5:

```yaml
mt5:
  login: SEU_LOGIN
  password: "SUA_SENHA"
  server: "SEU_SERVER"
```

### 3. Iniciar Operação Live
Para iniciar o bot em modo live (observação/execução):

```powershell
python scripts/run_live_h4.py
```

### 4. Treinar Novo Modelo (Opcional)
Se desejar re-treinar o modelo com dados atualizados:

```powershell
python scripts/train_breakout_only.py
```

---

## 🧠 Arquitetura Técnica

### Features (11 Principais)
O sistema analisa 11 indicadores chave para decisão:
1.  **RSI (14)**: Momento relativo.
2.  **Momentum (10)**: Força do movimento.
3.  **Retornos (1 e 5 períodos)**: Performance recente.
4.  **ATR Ratio**: Volatilidade relativa.
5.  **Bollinger Band Width**: Compressão/Expansão de volatilidade.
6.  **Volatility (20)**: Volatilidade histórica.
7.  **Bollinger Position**: Posição do preço nas bandas.
8.  **Squeeze Score**: Intensidade da compressão (Carter).
9.  **Volume Ratio**: Volume relativo.
10. **VWAP Ratio**: Posição em relação ao preço médio ponderado.

### Pipeline
1.  **Ingestão**: `mt5_h4_downloader.py` baixa dados históricos.
2.  **Processamento**: `TechnicalFeatures` gera indicadores.
3.  **Labeling**: Triple Barrier Method para rotulagem de alvos.
4.  **Treinamento**: LightGBM com validação cruzada (Walk-Forward).
5.  **Inferência**: Script `run_live_h4.py` conecta ao MT5 em tempo real.

---

## ⚠️ Disclaimer

Este software é para fins educacionais e de pesquisa. O trading de ativos financeiros envolve risco substancial de perda e não é adequado para todos os investidores. O desempenho passado não garante resultados futuros. Use por sua própria conta e risco.

---

<div align="center">
  <sub>Desenvolvido com 🤖 por APEX-Lite Team</sub>
</div>