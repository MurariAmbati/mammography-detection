"""
Visualization for Mammography Evaluation
========================================

Creates publication-quality visualizations:
- ROC curves
- Precision-Recall curves
- Calibration diagrams
- CAM overlays
- Failure case galleries
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import torch

from sklearn.metrics import roc_curve, precision_recall_curve, auc
from .calibration import reliability_diagram_data, CalibrationResult


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "ROC Curve",
    save_path: Optional[Path] = None,
    show_optimal: bool = True,
    subgroups: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> plt.Figure:
    """
    Plot ROC curve with AUC.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        title: Plot title
        save_path: Path to save figure
        show_optimal: Show optimal operating point
        subgroups: Optional subgroup data {name: (y_true, y_pred)}
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Main ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'Overall (AUC = {roc_auc:.3f})')
    
    # Optimal point (Youden's J)
    if show_optimal:
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        ax.plot(fpr[optimal_idx], tpr[optimal_idx], 'bo', markersize=10,
                label=f'Optimal (sens={tpr[optimal_idx]:.2f}, spec={1-fpr[optimal_idx]:.2f})')
    
    # Subgroup curves
    if subgroups:
        colors = ['green', 'orange', 'red']
        for i, (name, (sub_true, sub_pred)) in enumerate(subgroups.items()):
            if len(np.unique(sub_true)) > 1:
                sub_fpr, sub_tpr, _ = roc_curve(sub_true, sub_pred)
                sub_auc = auc(sub_fpr, sub_tpr)
                ax.plot(sub_fpr, sub_tpr, color=colors[i % len(colors)],
                       linewidth=1.5, linestyle='--',
                       label=f'{name} (AUC = {sub_auc:.3f})')
    
    # Reference line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    
    # Clinically relevant operating points
    # 90% specificity line
    ax.axvline(x=0.1, color='gray', linestyle=':', alpha=0.5)
    ax.text(0.12, 0.1, '90% Specificity', fontsize=9, alpha=0.7)
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_precision_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Precision-Recall Curve",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted probabilities
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    pr_auc = auc(recall, precision)
    
    ax.plot(recall, precision, 'b-', linewidth=2, label=f'AP = {pr_auc:.3f}')
    
    # Baseline (random classifier)
    baseline = y_true.mean()
    ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5,
               label=f'Baseline = {baseline:.3f}')
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
    ax.set_ylabel('Precision (PPV)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_calibration_curve(
    calibration_result: CalibrationResult,
    title: str = "Calibration Curve",
    save_path: Optional[Path] = None,
    show_histogram: bool = True,
) -> plt.Figure:
    """
    Plot reliability diagram (calibration curve).
    
    Args:
        calibration_result: CalibrationResult from reliability_diagram_data
        title: Plot title
        save_path: Path to save figure
        show_histogram: Show confidence histogram
        
    Returns:
        matplotlib Figure
    """
    if show_histogram:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10),
                                        gridspec_kw={'height_ratios': [3, 1]})
    else:
        fig, ax1 = plt.subplots(figsize=(8, 8))
    
    # Main calibration curve
    bin_centers = [(calibration_result.bin_edges[i] + calibration_result.bin_edges[i+1]) / 2
                   for i in range(len(calibration_result.bin_edges) - 1)]
    
    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect Calibration')
    
    # Calibration curve
    ax1.plot(bin_centers, calibration_result.bin_accuracies, 'bo-',
             linewidth=2, markersize=8, label='Model')
    
    # Fill gap (miscalibration)
    ax1.fill_between(bin_centers, calibration_result.bin_accuracies, bin_centers,
                     alpha=0.2, color='red', label='Miscalibration')
    
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    ax1.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax1.set_ylabel('Fraction of Positives', fontsize=12)
    ax1.set_title(f'{title}\nECE = {calibration_result.ece:.3f}, MCE = {calibration_result.mce:.3f}',
                  fontsize=14)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Confidence histogram
    if show_histogram:
        ax2.bar(bin_centers, calibration_result.bin_counts,
                width=1/len(bin_centers), edgecolor='black', alpha=0.7)
        ax2.set_xlim([0, 1])
        ax2.set_xlabel('Predicted Probability', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_cam_overlay(
    image: np.ndarray,
    cam: np.ndarray,
    annotation: Optional[Tuple[int, int, int]] = None,
    prediction: Optional[Dict] = None,
    title: str = "",
    save_path: Optional[Path] = None,
    colormap: str = 'jet',
    alpha: float = 0.5,
) -> plt.Figure:
    """
    Plot mammogram with CAM overlay and annotation.
    
    Args:
        image: Mammogram image (H, W)
        cam: CAM heatmap (H, W)
        annotation: Optional (x, y, radius) annotation
        prediction: Optional prediction dict with prob, uncertainty, triage
        title: Plot title
        save_path: Path to save figure
        colormap: Colormap for CAM
        alpha: CAM overlay transparency
        
    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original', fontsize=12)
    axes[0].axis('off')
    
    # CAM heatmap
    axes[1].imshow(cam, cmap=colormap)
    axes[1].set_title('CAM', fontsize=12)
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(image, cmap='gray')
    cam_overlay = axes[2].imshow(cam, cmap=colormap, alpha=alpha)
    
    # Add annotation circle if provided
    if annotation is not None:
        x, y, r = annotation
        circle = plt.Circle((x, y), r, fill=False, color='lime',
                            linewidth=2, linestyle='--')
        axes[2].add_patch(circle)
        axes[2].plot(x, y, 'g+', markersize=15, markeredgewidth=2)
    
    # Add prediction info
    if prediction:
        info_text = f"P(malignant) = {prediction.get('prob', 0):.3f}\n"
        info_text += f"Uncertainty = {prediction.get('uncertainty', 0):.3f}\n"
        info_text += f"Triage: {prediction.get('triage', 'N/A')}"
        
        axes[2].text(0.02, 0.98, info_text, transform=axes[2].transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    axes[2].set_title('Overlay', fontsize=12)
    axes[2].axis('off')
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_failure_cases(
    images: List[np.ndarray],
    cams: List[np.ndarray],
    predictions: List[Dict],
    labels: List[int],
    annotations: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    save_path: Optional[Path] = None,
    n_cols: int = 4,
) -> plt.Figure:
    """
    Plot gallery of failure cases (high uncertainty or misclassification).
    
    Args:
        images: List of mammogram images
        cams: List of CAM heatmaps
        predictions: List of prediction dicts
        labels: List of true labels
        annotations: Optional list of (x, y, r) annotations
        save_path: Path to save figure
        n_cols: Number of columns
        
    Returns:
        matplotlib Figure
    """
    n_samples = len(images)
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 5 * n_rows))
    axes = axes.flatten() if n_samples > 1 else [axes]
    
    for i, (img, cam, pred, label) in enumerate(zip(images, cams, predictions, labels)):
        if i >= len(axes):
            break
        
        ax = axes[i]
        
        # Show image with CAM overlay
        ax.imshow(img, cmap='gray')
        ax.imshow(cam, cmap='jet', alpha=0.4)
        
        # Add annotation if available
        if annotations and annotations[i] is not None:
            x, y, r = annotations[i]
            circle = plt.Circle((x, y), r, fill=False, color='lime',
                                linewidth=2, linestyle='--')
            ax.add_patch(circle)
        
        # Create title with prediction info
        pred_label = 1 if pred.get('prob', 0) > 0.5 else 0
        correct = pred_label == label
        
        title = f"True: {'Malignant' if label else 'Benign'}\n"
        title += f"Pred: {pred.get('prob', 0):.2f} ± {pred.get('uncertainty', 0):.2f}\n"
        title += f"Triage: {pred.get('triage', 'N/A')}"
        
        ax.set_title(title, fontsize=9,
                    color='green' if correct else 'red')
        ax.axis('off')
    
    # Hide unused axes
    for i in range(n_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Failure Cases Analysis', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig


def plot_density_analysis(
    metrics_by_density: Dict[str, Dict],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot performance analysis by tissue density.
    
    Args:
        metrics_by_density: Dict with metrics per density type
        save_path: Path to save figure
        
    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    densities = list(metrics_by_density.keys())
    
    # AUC by density
    aucs = [metrics_by_density[d].get('auc', 0) or 0 for d in densities]
    axes[0].bar(densities, aucs, color=['green', 'orange', 'red'], alpha=0.7)
    axes[0].set_ylabel('AUC', fontsize=12)
    axes[0].set_title('AUC by Tissue Density', fontsize=14)
    axes[0].set_ylim([0, 1])
    for i, v in enumerate(aucs):
        axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
    
    # Sample count by density
    counts = [metrics_by_density[d].get('n_samples', 0) for d in densities]
    axes[1].bar(densities, counts, color=['green', 'orange', 'red'], alpha=0.7)
    axes[1].set_ylabel('Sample Count', fontsize=12)
    axes[1].set_title('Sample Distribution', fontsize=14)
    for i, v in enumerate(counts):
        axes[1].text(i, v + 1, str(v), ha='center', fontsize=10)
    
    # Positive rate by density
    pos_rates = [metrics_by_density[d].get('positive_rate', 0) for d in densities]
    axes[2].bar(densities, pos_rates, color=['green', 'orange', 'red'], alpha=0.7)
    axes[2].set_ylabel('Positive Rate', fontsize=12)
    axes[2].set_title('Malignancy Rate by Density', fontsize=14)
    axes[2].set_ylim([0, 1])
    for i, v in enumerate(pos_rates):
        axes[2].text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_evaluation_report(
    metrics_result,
    calibration_result: CalibrationResult,
    output_dir: Path,
) -> Path:
    """
    Create comprehensive evaluation report with all visualizations.
    
    Args:
        metrics_result: MetricsResult from evaluation
        calibration_result: CalibrationResult from calibration evaluation
        output_dir: Directory to save report
        
    Returns:
        Path to report directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create summary text file
    summary_path = output_dir / "evaluation_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("MIAS Mammography Detection - Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("CLASSIFICATION METRICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"AUC: {metrics_result.auc:.4f}\n")
        f.write(f"Sensitivity @ 90% Specificity: {metrics_result.sensitivity_at_90_spec:.4f}\n")
        f.write(f"Specificity @ 90% Sensitivity: {metrics_result.specificity_at_90_sens:.4f}\n")
        f.write(f"Average Precision: {metrics_result.average_precision:.4f}\n\n")
        
        f.write("OPTIMAL OPERATING POINT\n")
        f.write("-" * 40 + "\n")
        f.write(f"Threshold: {metrics_result.optimal_threshold:.4f}\n")
        f.write(f"Sensitivity: {metrics_result.optimal_sensitivity:.4f}\n")
        f.write(f"Specificity: {metrics_result.optimal_specificity:.4f}\n\n")
        
        f.write("CALIBRATION METRICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"ECE: {calibration_result.ece:.4f}\n")
        f.write(f"MCE: {calibration_result.mce:.4f}\n\n")
        
        if metrics_result.subgroup_metrics:
            f.write("SUBGROUP ANALYSIS\n")
            f.write("-" * 40 + "\n")
            for group, group_metrics in metrics_result.subgroup_metrics.items():
                if isinstance(group_metrics, dict):
                    f.write(f"\n{group}:\n")
                    for k, v in group_metrics.items():
                        f.write(f"  {k}: {v}\n")
    
    print(f"Evaluation report saved to {output_dir}")
    return output_dir
