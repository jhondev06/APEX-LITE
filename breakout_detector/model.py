"""
Breakout Detector - Modelo LightGBM com calibração correta

Princípios quantitativos aplicados:
1. Temporal split (sem shuffle) - sem look-ahead bias
2. Calibração isotônica nos dados de TREINO (não validação)
3. Early stopping correto (eval_set = validação, fit só no treino)
4. Feature importance tracking para transparência
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    brier_score_loss, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional


class BreakoutModel:
    """
    Modelo probabilístico de detecção de rompimentos.

    Output:
    - probability: 0 a 1 (probabilidade de rompimento real)
    - direction: +1 (long) ou -1 (short)
    - confidence: HIGH / MEDIUM / LOW
    - breakout_type: squeeze_breakout / momentum_breakout / vol_expansion
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_params = config["model"]
        self.thresholds = config["thresholds"]
        self.model: Optional[LGBMClassifier] = None
        self.calibrated: Optional[CalibratedClassifierCV] = None
        self.scaler = StandardScaler()
        self.feature_names: list = []
        self.feature_importance: Optional[pd.DataFrame] = None
        self.train_metrics: dict = {}
        self.val_metrics: dict = {}

    def _temporal_split(self, X: pd.DataFrame, y: pd.Series) -> Tuple:
        """Split puramente temporal - sem shuffle, sem leakage"""
        cfg = self.config["validation"]
        n = len(X)
        train_end = int(n * cfg["train_ratio"])
        val_end = int(n * (cfg["train_ratio"] + cfg["val_ratio"]))

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_val = X.iloc[train_end:val_end]
        y_val = y.iloc[train_end:val_end]
        X_test = X.iloc[val_end:]
        y_test = y.iloc[val_end:]

        print(f"[Split Temporal] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
        print(f"  Train: {X_train.index[0]} → {X_train.index[-1]}")
        print(f"  Val:   {X_val.index[0]} → {X_val.index[-1]}")
        print(f"  Test:  {X_test.index[0]} → {X_test.index[-1]}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _metrics(self, y_true, y_pred, y_proba, name: str) -> dict:
        m = {
            "accuracy": (y_pred == y_true).mean(),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_proba) if y_true.nunique() > 1 else 0.5,
            "brier": brier_score_loss(y_true, y_proba),
        }
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        m["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
        m["npv"] = tn / (tn + fn) if (tn + fn) > 0 else 0
        print(f"\n[Metrics {name}]")
        print(f"  Accuracy: {m['accuracy']:.4f} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f}")
        print(f"  ROC-AUC: {m['roc_auc']:.4f} | Brier: {m['brier']:.4f}")
        print(f"  Especificidade: {m['specificity']:.4f} | VPN: {m['npv']:.4f}")
        print(f"  Matriz: TN={tn} FP={fp} FN={fn} TP={tp}")
        return m

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Treina o modelo com split temporal e calibração correta"""
        self.feature_names = list(X.columns)

        X_train, X_val, X_test, y_train, y_val, y_test = self._temporal_split(X, y)

        # Escalar
        X_train_s = pd.DataFrame(
            self.scaler.fit_transform(X_train), index=X_train.index, columns=X.columns
        )
        X_val_s = pd.DataFrame(
            self.scaler.transform(X_val), index=X_val.index, columns=X.columns
        )
        X_test_s = pd.DataFrame(
            self.scaler.transform(X_test), index=X_test.index, columns=X.columns
        )

        # Balanceamento para classes desbalanceadas (80-90% falsos rompimentos)
        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
        scale_pos_weight = neg / (pos + 1)
        print(f"\n[Balanceamento] scale_pos_weight={scale_pos_weight:.1f} (neg={neg} pos={pos})")

        # Modelo base com balanceamento
        model_params_balanced = {**self.model_params, "scale_pos_weight": scale_pos_weight}
        self.model = LGBMClassifier(**model_params_balanced)
        self.model.fit(
            X_train_s, y_train,
            eval_set=[(X_val_s, y_val)],
            callbacks=[
                lgb.early_stopping(self.model_params.get("early_stopping_rounds", 100)),
                lgb.log_evaluation(100),
            ],
        )

        best_iter = getattr(self.model, "best_iteration_", None)
        if best_iter:
            print(f"\n[Training] Best iteration: {best_iter}")
            print(f"[Training] Train score: {self.model.score(X_train_s, y_train):.4f}")

        # Feature importance
        self.feature_importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)

        print("\n[Top 15 Features]")
        for _, row in self.feature_importance.head(15).iterrows():
            print(f"  {row['feature']:30s} {row['importance']:.4f}")

        # Métricas treino (não use para avaliar o modelo!)
        train_pred = self.model.predict(X_train_s)
        train_proba = self.model.predict_proba(X_train_s)[:, 1]
        self.train_metrics = self._metrics(y_train, train_pred, train_proba, "Treino")

        # Métricas validação
        val_pred = self.model.predict(X_val_s)
        val_proba = self.model.predict_proba(X_val_s)[:, 1]
        self.val_metrics = self._metrics(y_val, val_pred, val_proba, "Validação")

        # Calibração isotônica CORRETA: fit apenas nos dados de TREINO
        # Isso evita o data leakage do código original
        print("\n[Calibração] Isotônica nos dados de TREINO (sem leakage)")
        self.calibrated = CalibratedClassifierCV(
            LGBMClassifier(**{k: v for k, v in self.model_params.items()
                              if k not in ("early_stopping_rounds", "n_estimators")}),
            method="isotonic",
            cv=3,
        )
        self.calibrated.fit(X_train_s, y_train)

        # Métricas teste (OOS real)
        test_pred = self.calibrated.predict(X_test_s)
        test_proba = self.calibrated.predict_proba(X_test_s)[:, 1]
        test_metrics = self._metrics(y_test, test_pred, test_proba, "Teste (OOS)")

        return {
            "train": self.train_metrics,
            "val": self.val_metrics,
            "test": test_metrics,
            "feature_importance": self.feature_importance,
        }

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predição para novos dados.
        Retorna DataFrame com: probability, direction, confidence,
        signal, breakout_type, top_features_contributing
        """
        if self.model is None or self.calibrated is None:
            raise RuntimeError("Modelo não foi treinado. Execute train() primeiro.")

        X = features[self.feature_names].copy()
        X = X.fillna(X.median() if hasattr(X, 'median') else 0)
        X_s = pd.DataFrame(self.scaler.transform(X), index=X.index, columns=self.feature_names)
        proba = self.calibrated.predict_proba(X_s)[:, 1]

        results = []
        for i, p in enumerate(proba):
            idx = X.index[i]

            direction = self._determine_direction(features.iloc[i], p)
            confidence = self._confidence_level(p)
            signal = self._signal(p, confidence, direction)
            btype = self._breakout_type(features.iloc[i])

            results.append({
                "timestamp": idx,
                "probability": float(p),
                "direction": direction,
                "direction_label": "COMPRA" if direction == 1 else "VENDA",
                "confidence": confidence,
                "signal": signal,
                "breakout_type": btype,
                "squeeze_intensity": float(features.iloc[i].get("squeeze_intensity", 0)),
                "atr_expanding": int(features.iloc[i].get("atr_expanding", 0)),
                "volume_spike": int(features.iloc[i].get("volume_spike", 0)),
                "trend_strength": float(features.iloc[i].get("trend_strength", 0)),
            })

        return pd.DataFrame(results).set_index("timestamp")

    def _determine_direction(self, row: pd.Series, proba: float) -> int:
        bb_pos = row.get("bb_position", 0.5)
        trend = row.get("trend_strength", 0)
        rsi = row.get("rsi_14", 50)
        buy_vol = row.get("buy_volume_ratio", 0.5)

        score = 0
        if bb_pos > 0.8:
            score += 2
        if trend > 0.002:
            score += 1
        if rsi > 55:
            score += 1
        if buy_vol > 0.55:
            score += 1

        if bb_pos < 0.2:
            score -= 2
        if trend < -0.002:
            score -= 1
        if rsi < 45:
            score -= 1
        if buy_vol < 0.45:
            score -= 1

        return 1 if score >= 0 else -1

    def _confidence_level(self, proba: float) -> str:
        # Thresholds relativos: em classes muito desbalanceadas (8% reais),
        # uma prob de 0.30 ja e 3.75x a taxa base - sinal util
        if proba >= 0.50:
            return "HIGH"
        elif proba >= 0.30:
            return "MEDIUM"
        elif proba >= 0.15:
            return "LOW"
        else:
            return "NONE"

    def _signal(self, proba: float, confidence: str, direction: int) -> str:
        if confidence == "NONE":
            return "AGUARDAR"
        if confidence == "HIGH":
            return f"ENTRADA_FORTE_{'LONG' if direction == 1 else 'SHORT'}"
        if confidence == "MEDIUM":
            return f"ENTRADA_MODERADA_{'LONG' if direction == 1 else 'SHORT'}"
        if confidence == "LOW":
            return f"WATCH_{'LONG' if direction == 1 else 'SHORT'}"
        return "AGUARDAR"

    def _breakout_type(self, row: pd.Series) -> str:
        squeeze = row.get("squeeze_intensity", 0)
        vol_exp = row.get("vol_expanding", 0)
        atr_acc = row.get("atr_acceleration", 0)
        if squeeze > 0.3:
            return "SQUEEZE_BREAKOUT"
        if vol_exp and atr_acc > 0.1:
            return "VOLATILITY_EXPANSION"
        return "MOMENTUM_BREAKOUT"

    def save(self, filepath: str):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "calibrated": self.calibrated,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "train_metrics": self.train_metrics,
            "val_metrics": self.val_metrics,
            "config": self.config,
            "timestamp": datetime.now().isoformat(),
        }
        joblib.dump(data, path)
        print(f"[Modelo salvo] {path}")

    @classmethod
    def load(cls, filepath: str, config: dict = None) -> "BreakoutModel":
        data = joblib.load(filepath)
        obj = cls(config or data["config"])
        obj.model = data["model"]
        obj.calibrated = data["calibrated"]
        obj.scaler = data["scaler"]
        obj.feature_names = data["feature_names"]
        obj.feature_importance = data["feature_importance"]
        obj.train_metrics = data["train_metrics"]
        obj.val_metrics = data["val_metrics"]
        print(f"[Modelo carregado] {filepath}")
        return obj
