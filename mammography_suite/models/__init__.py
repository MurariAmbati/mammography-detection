"""
Model components for MIAS Mammography Detection Suite
"""

from .backbone import get_backbone, BackboneType
from .heads import (
    MalignancyHead,
    AbnormalityHead,
    CAMHead,
    UncertaintyHead,
)
from .mammography_net import (
    MammographyNet,
    MammographyNetOutput,
    MammographyNetWithAsymmetry,
    create_model,
    create_paired_model,
)
from .asymmetry import AsymmetryModule, BreastPairEncoder
from .uncertainty import MCDropout, enable_mc_dropout, compute_uncertainty

__all__ = [
    'get_backbone',
    'BackboneType',
    'MalignancyHead',
    'AbnormalityHead',
    'CAMHead',
    'UncertaintyHead',
    'MammographyNet',
    'MammographyNetOutput',
    'MammographyNetWithAsymmetry',
    'create_model',
    'create_paired_model',
    'AsymmetryModule',
    'BreastPairEncoder',
    'MCDropout',
    'enable_mc_dropout',
    'compute_uncertainty',
]
