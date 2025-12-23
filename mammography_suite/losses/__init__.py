"""
Loss functions for MIAS Mammography Detection Suite
"""

from .multi_task_loss import (
    MultiTaskLoss,
    MalignancyLoss,
    AbnormalityLoss,
    DensityLoss,
)
from .cam_alignment import (
    CAMAlignmentLoss,
    WeakLocalizationLoss,
    CircularMaskLoss,
)

__all__ = [
    'MultiTaskLoss',
    'MalignancyLoss',
    'AbnormalityLoss',
    'DensityLoss',
    'CAMAlignmentLoss',
    'WeakLocalizationLoss',
    'CircularMaskLoss',
]
