#!/usr/bin/env python3
"""
APEX-Lite Main Entrypoint

Este arquivo fornece um ponto de entrada simples para o projeto.
Ele delega para scripts/main.py se disponível, ou mostra instruções básicas.
"""

import sys
from pathlib import Path


def main() -> int:
    try:
        # Delegar para scripts/main.py se existir
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from scripts.main import main as scripts_main  # type: ignore
        return scripts_main()
    except Exception:
        print("APEX-Lite - Entrypoint")
        print("Use os scripts da pasta 'scripts/':")
        print("  - python scripts/test_system.py")
        print("  - python scripts/train_models.py")
        print("  - python scripts/run_backtest.py")
        print("  - python scripts/run_apex_lite_pipeline.py")
        return 0


if __name__ == "__main__":
    sys.exit(main())