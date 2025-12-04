"""APEX-Lite: Sistema de Trading Algorítmico para Criptomoedas

Um sistema lean de trading algorítmico focado em:
- Detecção de breakouts e tendências em criptomoedas
- Ensemble de especialistas com gating inteligente
- Execução automática com gestão de risco
- Monitoramento via Telegram Bot
"""

__version__ = "0.1.0"
__author__ = "APEX Team"

from apex_lite.utils.config import Config
from apex_lite.utils.logger import setup_logger

# Configuração global
config = Config()
logger = setup_logger()

__all__ = [
    "config",
    "logger",
    "__version__",
    "__author__"
]