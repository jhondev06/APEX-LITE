"""Breakout Detector - Detector Probabilistico de Rompimentos

Pipeline completo: download -> features -> labels -> treino -> predicao.
Implementacao canonica do detector de breakouts para APEX-Lite.
"""

from .features import BreakoutFeatures
from .labeling import BreakoutLabeler
from .model import BreakoutModel
from .pipeline import BreakoutPipeline

__all__ = [
    "BreakoutFeatures",
    "BreakoutLabeler",
    "BreakoutModel",
    "BreakoutPipeline",
]
