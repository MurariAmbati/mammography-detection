"""
MIAS v1.21 Mammography Detection Suite
======================================

A screening triage + localization + uncertainty system designed 
under small-data constraints for mammography research.

Core Capabilities:
- Exam-level malignancy risk (screening triage)
- Weakly supervised lesion localization
- Morphology classification
- Density-aware calibration

Technical Novelties:
- Weakly supervised lesion localization using only point-radius labels
- Asymmetry-aware breast-pair reasoning
- Density-conditioned uncertainty calibration
- Multi-task morphology + malignancy learning
- Screening-oriented triage rather than binary diagnosis
"""

__version__ = "1.21"
__author__ = "Mammography Detection Suite"

from . import config
from . import data
from . import models
from . import losses
from . import evaluation
from . import inference
from . import training
