"""
Inference module for MIAS Mammography Detection Suite
"""

from .triage import (
    TriageSystem,
    TriageResult,
    TRIAGE_CLEAR,
    TRIAGE_REVIEW,
    TRIAGE_URGENT,
)
from .predictor import (
    MammographyPredictor,
    PredictionResult,
    BatchPredictionResult,
)

__all__ = [
    'TriageSystem',
    'TriageResult',
    'TRIAGE_CLEAR',
    'TRIAGE_REVIEW',
    'TRIAGE_URGENT',
    'MammographyPredictor',
    'PredictionResult',
    'BatchPredictionResult',
]
