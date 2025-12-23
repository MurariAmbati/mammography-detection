"""
Evaluation module for MIAS Mammography Detection Suite
"""

from .metrics import (
    compute_auc,
    compute_sensitivity_at_specificity,
    compute_specificity_at_sensitivity,
    compute_confusion_matrix,
    compute_classification_metrics,
    compute_localization_iou,
    MammographyMetrics,
)
from .calibration import (
    compute_ece,
    compute_mce,
    reliability_diagram_data,
    CalibrationEvaluator,
)
from .visualization import (
    plot_roc_curve,
    plot_precision_recall,
    plot_calibration_curve,
    plot_cam_overlay,
    plot_failure_cases,
    create_evaluation_report,
)

__all__ = [
    'compute_auc',
    'compute_sensitivity_at_specificity',
    'compute_specificity_at_sensitivity',
    'compute_confusion_matrix',
    'compute_classification_metrics',
    'compute_localization_iou',
    'MammographyMetrics',
    'compute_ece',
    'compute_mce',
    'reliability_diagram_data',
    'CalibrationEvaluator',
    'plot_roc_curve',
    'plot_precision_recall',
    'plot_calibration_curve',
    'plot_cam_overlay',
    'plot_failure_cases',
    'create_evaluation_report',
]
