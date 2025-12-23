"""
Evaluation Metrics for Mammography Detection
============================================

Research-grade metrics, not Kaggle-style:
1. AUC (overall)
2. Sensitivity @ 90% specificity (clinically relevant)
3. CAM localization overlap (IoU vs circle)
4. Expected Calibration Error (ECE)
5. Subgroup AUC by tissue density
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from dataclasses import dataclass


@dataclass
class MetricsResult:
    """Container for evaluation metrics"""
    auc: float
    sensitivity_at_90_spec: float
    specificity_at_90_sens: float
    optimal_threshold: float
    optimal_sensitivity: float
    optimal_specificity: float
    average_precision: float
    ece: float
    subgroup_metrics: Dict[str, Dict]


def compute_auc(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Compute Area Under ROC Curve.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        
    Returns:
        AUC score
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    
    # Handle edge cases
    if len(np.unique(y_true)) < 2:
        return 0.5
    
    return roc_auc_score(y_true, y_pred)


def compute_sensitivity_at_specificity(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    target_specificity: float = 0.90,
) -> Tuple[float, float]:
    """
    Compute sensitivity at a given specificity level.
    
    This is clinically meaningful for screening:
    - High specificity = few false positives
    - Report sensitivity at that operating point
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        target_specificity: Target specificity level
        
    Returns:
        (sensitivity, threshold)
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    
    # Specificity = 1 - FPR
    specificities = 1 - fpr
    
    # Find threshold closest to target specificity
    idx = np.argmin(np.abs(specificities - target_specificity))
    
    return tpr[idx], thresholds[idx]


def compute_specificity_at_sensitivity(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    target_sensitivity: float = 0.90,
) -> Tuple[float, float]:
    """
    Compute specificity at a given sensitivity level.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        target_sensitivity: Target sensitivity level
        
    Returns:
        (specificity, threshold)
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    
    # Find threshold closest to target sensitivity
    idx = np.argmin(np.abs(tpr - target_sensitivity))
    
    specificity = 1 - fpr[idx]
    
    return specificity, thresholds[idx]


def compute_confusion_matrix(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Compute confusion matrix at given threshold.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        threshold: Classification threshold
        
    Returns:
        Confusion matrix (2x2)
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    return confusion_matrix(y_true, y_pred_binary)


def compute_classification_metrics(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        threshold: Classification threshold
        
    Returns:
        Dict with metrics
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    
    # Binary predictions
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    
    # Metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
    
    # Balanced accuracy
    balanced_accuracy = (sensitivity + specificity) / 2
    
    return {
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'npv': npv,
        'f1_score': f1,
        'balanced_accuracy': balanced_accuracy,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
    }


def compute_localization_iou(
    cam: Union[np.ndarray, torch.Tensor],
    target_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> float:
    """
    Compute IoU between CAM and circular annotation.
    
    Args:
        cam: Predicted CAM (H, W)
        target_mask: Circular target mask (H, W)
        threshold: Threshold to binarize CAM
        
    Returns:
        IoU score
    """
    cam = _to_numpy(cam)
    target_mask = _to_numpy(target_mask)
    
    # Ensure 2D
    if cam.ndim > 2:
        cam = cam.squeeze()
    if target_mask.ndim > 2:
        target_mask = target_mask.squeeze()
    
    # Normalize CAM
    if cam.max() > 0:
        cam = cam / cam.max()
    
    # Binarize
    cam_binary = (cam >= threshold).astype(float)
    target_binary = (target_mask >= threshold).astype(float)
    
    # IoU
    intersection = (cam_binary * target_binary).sum()
    union = cam_binary.sum() + target_binary.sum() - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def compute_pointing_accuracy(
    cam: Union[np.ndarray, torch.Tensor],
    center_x: int,
    center_y: int,
    radius: int,
    tolerance_ratio: float = 1.0,
) -> bool:
    """
    Check if CAM peak is within tolerance of annotation center.
    
    Args:
        cam: Predicted CAM
        center_x, center_y: Annotation center
        radius: Annotation radius
        tolerance_ratio: Tolerance as ratio of radius
        
    Returns:
        Whether peak is within tolerance
    """
    cam = _to_numpy(cam).squeeze()
    
    # Find peak
    peak_idx = np.unravel_index(cam.argmax(), cam.shape)
    peak_y, peak_x = peak_idx
    
    # Distance to center
    dist = np.sqrt((peak_x - center_x)**2 + (peak_y - center_y)**2)
    
    return dist <= radius * tolerance_ratio


class MammographyMetrics:
    """
    Comprehensive evaluation for mammography detection.
    
    Computes:
    - Overall metrics (AUC, sensitivity @ specificity)
    - Localization metrics (IoU, pointing accuracy)
    - Calibration metrics (ECE, MCE)
    - Subgroup metrics by density
    """
    
    def __init__(
        self,
        target_specificity: float = 0.90,
        localization_threshold: float = 0.5,
        n_calibration_bins: int = 15,
    ):
        self.target_specificity = target_specificity
        self.localization_threshold = localization_threshold
        self.n_calibration_bins = n_calibration_bins
        
        # Accumulators
        self.reset()
    
    def reset(self):
        """Reset accumulators"""
        self.all_preds = []
        self.all_labels = []
        self.all_densities = []
        self.all_ious = []
        self.all_abnormality_preds = []
        self.all_abnormality_labels = []
    
    def update(
        self,
        preds: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        densities: Optional[Union[np.ndarray, torch.Tensor]] = None,
        cams: Optional[Union[np.ndarray, torch.Tensor]] = None,
        target_masks: Optional[Union[np.ndarray, torch.Tensor]] = None,
        abnormality_preds: Optional[Union[np.ndarray, torch.Tensor]] = None,
        abnormality_labels: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ):
        """Update with batch predictions"""
        self.all_preds.append(_to_numpy(preds))
        self.all_labels.append(_to_numpy(labels))
        
        if densities is not None:
            self.all_densities.append(_to_numpy(densities))
        
        if cams is not None and target_masks is not None:
            cams = _to_numpy(cams)
            masks = _to_numpy(target_masks)
            
            for i in range(len(cams)):
                if masks[i].sum() > 0:  # Has annotation
                    iou = compute_localization_iou(
                        cams[i], masks[i], self.localization_threshold
                    )
                    self.all_ious.append(iou)
        
        if abnormality_preds is not None and abnormality_labels is not None:
            self.all_abnormality_preds.append(_to_numpy(abnormality_preds))
            self.all_abnormality_labels.append(_to_numpy(abnormality_labels))
    
    def compute(self) -> MetricsResult:
        """Compute all metrics"""
        # Concatenate all predictions
        preds = np.concatenate(self.all_preds).flatten()
        labels = np.concatenate(self.all_labels).flatten()
        
        # Overall metrics
        auc = compute_auc(labels, preds)
        sens_at_spec, threshold = compute_sensitivity_at_specificity(
            labels, preds, self.target_specificity
        )
        spec_at_sens, _ = compute_specificity_at_sensitivity(
            labels, preds, 0.90
        )
        
        # Find optimal threshold (Youden's J)
        fpr, tpr, thresholds = roc_curve(labels, preds)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_sensitivity = tpr[optimal_idx]
        optimal_specificity = 1 - fpr[optimal_idx]
        
        # Average precision
        ap = average_precision_score(labels, preds) if len(np.unique(labels)) > 1 else 0.0
        
        # ECE
        ece = self._compute_ece(preds, labels)
        
        # Subgroup metrics
        subgroup_metrics = {}
        if self.all_densities:
            densities = np.concatenate(self.all_densities).flatten()
            subgroup_metrics = self._compute_subgroup_metrics(preds, labels, densities)
        
        # Add localization metrics
        if self.all_ious:
            subgroup_metrics['localization'] = {
                'mean_iou': np.mean(self.all_ious),
                'median_iou': np.median(self.all_ious),
                'iou_std': np.std(self.all_ious),
            }
        
        return MetricsResult(
            auc=auc,
            sensitivity_at_90_spec=sens_at_spec,
            specificity_at_90_sens=spec_at_sens,
            optimal_threshold=optimal_threshold,
            optimal_sensitivity=optimal_sensitivity,
            optimal_specificity=optimal_specificity,
            average_precision=ap,
            ece=ece,
            subgroup_metrics=subgroup_metrics,
        )
    
    def _compute_ece(
        self,
        preds: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """Compute Expected Calibration Error"""
        bin_boundaries = np.linspace(0, 1, self.n_calibration_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (preds > bin_lower) & (preds <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = labels[in_bin].mean()
                avg_confidence_in_bin = preds[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def _compute_subgroup_metrics(
        self,
        preds: np.ndarray,
        labels: np.ndarray,
        densities: np.ndarray,
    ) -> Dict[str, Dict]:
        """Compute metrics by density subgroup"""
        density_names = {0: 'FAT', 1: 'GLA', 2: 'DEN'}
        subgroup_metrics = {}
        
        for density_idx, density_name in density_names.items():
            mask = densities == density_idx
            
            if mask.sum() < 10:  # Skip small groups
                continue
            
            group_preds = preds[mask]
            group_labels = labels[mask]
            
            if len(np.unique(group_labels)) < 2:
                subgroup_metrics[density_name] = {
                    'n_samples': int(mask.sum()),
                    'auc': None,
                    'positive_rate': float(group_labels.mean()),
                }
            else:
                subgroup_metrics[density_name] = {
                    'n_samples': int(mask.sum()),
                    'auc': compute_auc(group_labels, group_preds),
                    'positive_rate': float(group_labels.mean()),
                }
        
        return subgroup_metrics


def _to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert to numpy array"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class AbnormalityMetrics:
    """Metrics for abnormality type classification"""
    
    def __init__(self, num_classes: int = 6):
        self.num_classes = num_classes
        self.class_names = ['CALC', 'CIRC', 'SPIC', 'MISC', 'ARCH', 'ASYM']
        self.reset()
    
    def reset(self):
        self.all_preds = []
        self.all_labels = []
    
    def update(
        self,
        preds: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
    ):
        """Update with batch predictions"""
        preds = _to_numpy(preds)
        labels = _to_numpy(labels)
        
        # Filter valid samples (not normal)
        valid = labels >= 0
        if valid.sum() > 0:
            self.all_preds.append(preds[valid])
            self.all_labels.append(labels[valid])
    
    def compute(self) -> Dict[str, float]:
        """Compute classification metrics"""
        if not self.all_preds:
            return {'accuracy': 0.0}
        
        preds = np.concatenate(self.all_preds)
        labels = np.concatenate(self.all_labels)
        
        # Get predicted classes
        if preds.ndim > 1:
            pred_classes = preds.argmax(axis=1)
        else:
            pred_classes = preds
        
        # Overall accuracy
        accuracy = (pred_classes == labels).mean()
        
        # Per-class accuracy
        per_class = {}
        for i, name in enumerate(self.class_names):
            mask = labels == i
            if mask.sum() > 0:
                per_class[name] = (pred_classes[mask] == i).mean()
        
        return {
            'accuracy': accuracy,
            'per_class': per_class,
        }
