"""
Breakout Detector - Script de Execução

Uso diário:
    python -m breakout_detector.run

Ou modo rápido (sem download):
    python -m breakout_detector.run --skip-download
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from breakout_detector.pipeline import BreakoutPipeline


def main():
    parser = argparse.ArgumentParser(description="Breakout Detector - Detector Probabilístico de Rompimentos")
    parser.add_argument("--config", default=None, help="Caminho para config.yaml")
    parser.add_argument("--symbols", nargs="+", default=None, help="Símbolos (ex: BTCUSDT ETHUSDT)")
    parser.add_argument("--skip-download", action="store_true", help="Pular download de dados")
    parser.add_argument("--predict-only", action="store_true", help="Apenas gerar predições (modelo já treinado)")
    parser.add_argument("--symbol", default="BTCUSDT", help="Símbolo para predição")
    args = parser.parse_args()

    pipeline = BreakoutPipeline(args.config)

    if args.predict_only:
        preds = pipeline.predict(args.symbol)
        if not preds.empty:
            print("\n" + "=" * 50)
            for _, row in preds.iterrows():
                print(f"\n[{row.name}]")
                print(f"  Probabilidade: {row['probability']:.4f}")
                print(f"  Direção:       {row['direction_label']}")
                print(f"  Confiança:     {row['confidence']}")
                print(f"  Sinal:         {row['signal']}")
                print(f"  Tipo:          {row['breakout_type']}")
    else:
        pipeline.run_full_pipeline(args.symbols, skip_download=args.skip_download)


if __name__ == "__main__":
    main()
