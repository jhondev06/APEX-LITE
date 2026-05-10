"""
Breakout Detector - Pipeline Completo
Orquestra: download → features → labels → treino → predição
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
import requests
import zipfile
import io
import time

from .features import BreakoutFeatures
from .labeling import BreakoutLabeler
from .model import BreakoutModel


class BreakoutPipeline:
    """Pipeline completo do detector de rompimentos"""

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self._setup_dirs()

    def _setup_dirs(self):
        for key, path in self.config["dirs"].items():
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)

    def download_data(self, symbol: str, days: int = None) -> pd.DataFrame:
        """
        Baixa dados históricos da Binance Vision.
        Se days=None, usa lookback_years da config.
        """
        if days is None:
            days = self.config["lookback_years"] * 365

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        interval = self.config["timeframe"]
        raw_dir = Path(self.config["dirs"]["data_raw"])

        print(f"\n[Download] {symbol} {interval} | {start_date.date()} → {end_date.date()}")

        all_data = []
        current = start_date

        while current <= end_date:
            date_str = current.strftime("%Y-%m-%d")
            filename = f"{symbol}-{interval}-{date_str}.zip"
            url = f"https://data.binance.vision/data/spot/daily/klines/{symbol}/{interval}/{filename}"

            try:
                time.sleep(0.05)
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                        csv_name = zf.namelist()[0]
                        with zf.open(csv_name) as f:
                            cols = ["open_time", "open", "high", "low", "close", "volume",
                                    "close_time", "quote_vol", "trades", "taker_buy_base",
                                    "taker_buy_quote", "ignore"]
                            df = pd.read_csv(f, names=cols)
                            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
                            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
                            for c in ["open", "high", "low", "close", "volume"]:
                                df[c] = pd.to_numeric(df[c], errors="coerce")
                            df.set_index("timestamp", inplace=True)
                            all_data.append(df)
            except Exception:
                pass

            current += timedelta(days=1)

        if not all_data:
            raise RuntimeError(f"Nenhum dado baixado para {symbol}")

        result = pd.concat(all_data).sort_index()
        result = result[~result.index.duplicated(keep="first")]
        result = result[result["volume"] > 0]

        # Salvar
        out = Path(self.config["dirs"]["data_processed"]) / f"{symbol}.parquet"
        result.to_parquet(out)
        print(f"  {len(result):,} candles salvos → {out}")
        return result

    def generate_features(self, symbol: str) -> pd.DataFrame:
        """Gera features de breakout"""
        data_path = Path(self.config["dirs"]["data_processed"]) / f"{symbol}.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"Dados não encontrados: {data_path}. Execute download_data() primeiro.")

        print(f"\n[Features] Gerando para {symbol}...")
        ohlcv = pd.read_parquet(data_path)
        gen = BreakoutFeatures(self.config)
        features = gen.generate(ohlcv)

        out = Path(self.config["dirs"]["features"]) / f"{symbol}_features.parquet"
        features.to_parquet(out)
        print(f"  {len(features.columns)} features x {len(features)} candles → {out}")
        return features

    def generate_labels(self, symbol: str) -> pd.DataFrame:
        """Gera labels triple-barrier para breakouts"""
        data_path = Path(self.config["dirs"]["data_processed"]) / f"{symbol}.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"Dados não encontrados: {data_path}.")

        print(f"\n[Labels] Gerando para {symbol}...")
        ohlcv = pd.read_parquet(data_path)
        labeler = BreakoutLabeler(self.config)
        labels = labeler.label(ohlcv)

        if labels.empty:
            print("  ERRO: Nenhum label gerado")
            return labels

        out = Path(self.config["dirs"]["labels"]) / f"{symbol}_labels.parquet"
        labels.to_parquet(out)
        print(f"  {len(labels)} labels → {out}")
        return labels

    def prepare_training_data(self, symbols: list = None) -> tuple:
        """Prepara X, y alinhados para treino multi-symbol"""
        if symbols is None:
            symbols = self.config["symbols"]

        all_X, all_y = [], []
        for sym in symbols:
            feat_path = Path(self.config["dirs"]["features"]) / f"{sym}_features.parquet"
            lbl_path = Path(self.config["dirs"]["labels"]) / f"{sym}_labels.parquet"

            if not feat_path.exists() or not lbl_path.exists():
                print(f"  Pulando {sym}: features ou labels ausentes")
                continue

            X_sym = pd.read_parquet(feat_path).dropna()
            y_sym = pd.read_parquet(lbl_path)

            common = X_sym.index.intersection(y_sym.index)
            all_X.append(X_sym.loc[common])
            all_y.append(y_sym.loc[common])

        if not all_X:
            raise RuntimeError("Nenhum dado de treino disponível")

        X = pd.concat(all_X).sort_index()
        y = pd.concat(all_y).sort_index()
        common = X.index.intersection(y.index)
        return X.loc[common], y.loc[common]["label"]

    def train(self, symbols: list = None) -> BreakoutModel:
        """Treina o modelo completo"""
        print("\n" + "=" * 60)
        print(" TREINANDO BREAKOUT DETECTOR")
        print("=" * 60)

        X, y = self.prepare_training_data(symbols)
        print(f"\n[Dataset] {len(X)} amostras | {len(X.columns)} features")
        print(f"  Classe 0 (falso): {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
        print(f"  Classe 1 (real):  {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")

        model = BreakoutModel(self.config)
        metrics = model.train(X, y)

        # Salvar
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(self.config["dirs"]["models"]) / f"breakout_detector_{timestamp}.joblib"
        model.save(str(out))

        # Link para latest
        latest = Path(self.config["dirs"]["models"]) / "breakout_detector_latest.joblib"
        model.save(str(latest))

        return model

    def predict(self, symbol: str, model_path: str = None) -> pd.DataFrame:
        """Gera predições para o símbolo mais recente"""
        if model_path is None:
            model_path = Path(self.config["dirs"]["models"]) / "breakout_detector_latest.joblib"

        model = BreakoutModel.load(str(model_path), self.config)

        feat_path = Path(self.config["dirs"]["features"]) / f"{symbol}_features.parquet"
        if not feat_path.exists():
            print(f"[Predict] Gerando features para {symbol} primeiro...")
            self.generate_features(symbol)

        features = pd.read_parquet(feat_path)
        latest = features.tail(10)

        predictions = model.predict(latest)

        # Salvar sinais
        out_dir = Path(self.config["dirs"]["signals"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = out_dir / f"breakout_signal_{symbol}_{ts}.jsonl"

        with open(out_file, "w") as f:
            for _, row in predictions.iterrows():
                f.write(row.to_json() + "\n")

        print(f"\n[Predict] {len(predictions)} sinais gerados → {out_file}")
        return predictions

    def run_full_pipeline(self, symbols: list = None, skip_download: bool = False):
        """Pipeline completo: download → features → labels → treino → predição"""
        if symbols is None:
            symbols = self.config["symbols"]

        print("\n" + "█" * 60)
        print("█ BREAKOUT DETECTOR - PIPELINE COMPLETO")
        print("█" * 60)

        for sym in symbols:
            if not skip_download:
                self.download_data(sym)
            self.generate_features(sym)
            self.generate_labels(sym)

        model = self.train(symbols)

        print("\n" + "=" * 60)
        print(" SINAIS MAIS RECENTES")
        print("=" * 60)

        for sym in symbols:
            preds = self.predict(sym)
            if not preds.empty:
                latest = preds.iloc[-1]
                print(f"\n  {sym}:")
                print(f"    Probabilidade: {latest['probability']:.4f}")
                print(f"    Direção:       {latest['direction_label']}")
                print(f"    Confiança:     {latest['confidence']}")
                print(f"    Sinal:         {latest['signal']}")
                print(f"    Tipo:          {latest['breakout_type']}")

        return model
