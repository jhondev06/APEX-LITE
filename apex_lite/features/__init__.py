"""Feature engineering module for APEX-Lite"""

from .feature_pipeline import FeaturePipeline
from .technical_features import TechnicalFeatures
from .labeling import TripleBarrierLabeling

# Alias for backward compatibility
TechnicalIndicators = TechnicalFeatures

__all__ = ['FeaturePipeline', 'TechnicalFeatures', 'TechnicalIndicators', 'TripleBarrierLabeling']