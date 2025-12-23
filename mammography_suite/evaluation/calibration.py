"""
Calibration Evaluation
======================

Calibration is MANDATORY for screening systems.
A well-calibrated model's predicted probabilities
reflect true frequencies.

Metrics:
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Reliability diagrams
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Union, Optional
from dataclasses import dataclass


@dataclass
class CalibrationResult:
    """Calibration evaluation results"""
    ece: float
    mce: float
    bin_accuracies: List[float]
    bin_confidences: List[float]
    bin_counts: List[int]
    bin_edges: List[float]


def compute_ece(
    predictions: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error.
    
    ECE = Σ |Bin| / N * |acc(Bin) - conf(Bin)|
    
    Lower is better. 0 = perfectly calibrated.
    
    Args:
        predictions: Predicted probabilities
        labels: True binary labels
        n_bins: Number of confidence bins
        
    Returns:
        ECE value
    """
    predictions = _to_numpy(predictions).flatten()
    labels = _to_numpy(labels).flatten()
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    ece = 0.0
    n_samples = len(predictions)
    
    for i in range(n_bins):
        in_bin = (predictions > bin_boundaries[i]) & (predictions <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.sum() / n_samples
        
        if prop_in_bin > 0:
            accuracy = labels[in_bin].mean()
            confidence = predictions[in_bin].mean()
            ece += prop_in_bin * np.abs(accuracy - confidence)
    
    return ece


def compute_mce(
    predictions: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    n_bins: int = 15,
) -> float:
    """
    Compute Maximum Calibration Error.
    
    MCE = max |acc(Bin) - conf(Bin)|
    
    Args:
        predictions: Predicted probabilities
        labels: True binary labels
        n_bins: Number of confidence bins
        
    Returns:
        MCE value
    """
    predictions = _to_numpy(predictions).flatten()
    labels = _to_numpy(labels).flatten()
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    max_error = 0.0
    
    for i in range(n_bins):
        in_bin = (predictions > bin_boundaries[i]) & (predictions <= bin_boundaries[i + 1])
        
        if in_bin.sum() > 0:
            accuracy = labels[in_bin].mean()
            confidence = predictions[in_bin].mean()
            error = np.abs(accuracy - confidence)
            max_error = max(max_error, error)
    
    return max_error


def reliability_diagram_data(
    predictions: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    n_bins: int = 15,
) -> CalibrationResult:
    """
    Compute data for reliability diagram.
    
    Args:
        predictions: Predicted probabilities
        labels: True binary labels
        n_bins: Number of confidence bins
        
    Returns:
        CalibrationResult with bin data
    """
    predictions = _to_numpy(predictions).flatten()
    labels = _to_numpy(labels).flatten()
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    for i in range(n_bins):
        in_bin = (predictions > bin_boundaries[i]) & (predictions <= bin_boundaries[i + 1])
        count = in_bin.sum()
        
        if count > 0:
            accuracy = labels[in_bin].mean()
            confidence = predictions[in_bin].mean()
        else:
            accuracy = 0.0
            confidence = (bin_boundaries[i] + bin_boundaries[i + 1]) / 2
        
        bin_accuracies.append(accuracy)
        bin_confidences.append(confidence)
        bin_counts.append(int(count))
    
    # Compute ECE and MCE
    ece = compute_ece(predictions, labels, n_bins)
    mce = compute_mce(predictions, labels, n_bins)
    
    return CalibrationResult(
        ece=ece,
        mce=mce,
        bin_accuracies=bin_accuracies,
        bin_confidences=bin_confidences,
        bin_counts=bin_counts,
        bin_edges=bin_boundaries.tolist(),
    )


class CalibrationEvaluator:
    """
    Comprehensive calibration evaluation.
    
    Includes:
    - Overall calibration metrics
    - Subgroup calibration (by density)
    - Temperature scaling
    """
    
    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins
        self.reset()
    
    def reset(self):
        """Reset accumulators"""
        self.all_preds = []
        self.all_labels = []
        self.all_densities = []
    
    def update(
        self,
        predictions: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        densities: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ):
        """Update with batch data"""
        self.all_preds.append(_to_numpy(predictions))
        self.all_labels.append(_to_numpy(labels))
        
        if densities is not None:
            self.all_densities.append(_to_numpy(densities))
    
    def compute(self) -> Dict[str, CalibrationResult]:
        """Compute calibration metrics"""
        predictions = np.concatenate(self.all_preds).flatten()
        labels = np.concatenate(self.all_labels).flatten()
        
        results = {}
        
        # Overall calibration
        results['overall'] = reliability_diagram_data(
            predictions, labels, self.n_bins
        )
        
        # Subgroup calibration
        if self.all_densities:
            densities = np.concatenate(self.all_densities).flatten()
            density_names = {0: 'FAT', 1: 'GLA', 2: 'DEN'}
            
            for density_idx, density_name in density_names.items():
                mask = densities == density_idx
                
                if mask.sum() >= 20:  # Need enough samples
                    results[density_name] = reliability_diagram_data(
                        predictions[mask],
                        labels[mask],
                        self.n_bins
                    )
        
        return results
    
    def compute_optimal_temperature(
        self,
        predictions: Optional[Union[np.ndarray, torch.Tensor]] = None,
        labels: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> float:
        """
        Find optimal temperature for calibration.
        
        Temperature scaling: p_calibrated = sigmoid(logit(p) / T)
        
        Returns:
            Optimal temperature value
        """
        if predictions is None:
            predictions = np.concatenate(self.all_preds).flatten()
            labels = np.concatenate(self.all_labels).flatten()
        else:
            predictions = _to_numpy(predictions).flatten()
            labels = _to_numpy(labels).flatten()
        
        # Convert to logits
        predictions = np.clip(predictions, 1e-7, 1 - 1e-7)
        logits = np.log(predictions / (1 - predictions))
        
        # Grid search for optimal temperature
        best_temperature = 1.0
        best_ece = compute_ece(predictions, labels, self.n_bins)
        
        for temp in np.linspace(0.1, 5.0, 50):
            scaled_logits = logits / temp
            scaled_probs = 1 / (1 + np.exp(-scaled_logits))
            
            ece = compute_ece(scaled_probs, labels, self.n_bins)
            
            if ece < best_ece:
                best_ece = ece
                best_temperature = temp
        
        return best_temperature
    
    def apply_temperature(
        self,
        predictions: Union[np.ndarray, torch.Tensor],
        temperature: float,
    ) -> np.ndarray:
        """Apply temperature scaling to predictions"""
        predictions = _to_numpy(predictions).flatten()
        predictions = np.clip(predictions, 1e-7, 1 - 1e-7)
        
        logits = np.log(predictions / (1 - predictions))
        scaled_logits = logits / temperature
        scaled_probs = 1 / (1 + np.exp(-scaled_logits))
        
        return scaled_probs


class DensityAwareCalibration:
    """
    Density-aware calibration evaluation.
    
    Critical insight: Dense tissue reduces sensitivity.
    Calibration should account for this by:
    - Having higher uncertainty for dense tissue
    - Potentially lower confidence predictions
    """
    
    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins
        
        # Expected calibration adjustments
        self.density_adjustments = {
            0: 1.0,   # FAT - baseline
            1: 1.1,   # GLA - slightly harder
            2: 1.3,   # DEN - significantly harder
        }
    
    def evaluate(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        densities: np.ndarray,
        uncertainties: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Evaluate density-aware calibration.
        
        Args:
            predictions: Predicted probabilities
            labels: True labels
            densities: Density class indices
            uncertainties: Optional uncertainty estimates
            
        Returns:
            Dict with calibration analysis
        """
        results = {}
        
        # Overall calibration
        results['overall'] = {
            'ece': compute_ece(predictions, labels, self.n_bins),
            'mce': compute_mce(predictions, labels, self.n_bins),
        }
        
        # Per-density calibration
        density_names = {0: 'FAT', 1: 'GLA', 2: 'DEN'}
        
        for density_idx, density_name in density_names.items():
            mask = densities == density_idx
            
            if mask.sum() < 20:
                continue
            
            density_preds = predictions[mask]
            density_labels = labels[mask]
            
            results[density_name] = {
                'ece': compute_ece(density_preds, density_labels, self.n_bins),
                'mce': compute_mce(density_preds, density_labels, self.n_bins),
                'n_samples': int(mask.sum()),
                'positive_rate': float(density_labels.mean()),
                'mean_confidence': float(density_preds.mean()),
            }
            
            # Uncertainty analysis if available
            if uncertainties is not None:
                density_uncert = uncertainties[mask]
                results[density_name]['mean_uncertainty'] = float(density_uncert.mean())
                
                # Check if uncertainty correlates with density
                expected_adjustment = self.density_adjustments[density_idx]
                results[density_name]['expected_uncertainty_ratio'] = expected_adjustment
        
        return results


def _to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert to numpy array"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class BrierScore:
    """
    Brier Score for probability calibration.
    
    BS = (1/N) Σ (p_i - y_i)²
    
    Lower is better. Combines calibration and refinement.
    """
    
    @staticmethod
    def compute(
        predictions: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
    ) -> float:
        """Compute Brier Score"""
        predictions = _to_numpy(predictions).flatten()
        labels = _to_numpy(labels).flatten()
        
        return float(np.mean((predictions - labels) ** 2))
    
    @staticmethod
    def decomposition(
        predictions: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        n_bins: int = 15,
    ) -> Dict[str, float]:
        """
        Decompose Brier Score into calibration and refinement.
        
        BS = Calibration + Refinement - Uncertainty
        
        Returns:
            Dict with decomposition components
        """
        predictions = _to_numpy(predictions).flatten()
        labels = _to_numpy(labels).flatten()
        
        # Overall metrics
        bs = float(np.mean((predictions - labels) ** 2))
        uncertainty = float(labels.mean() * (1 - labels.mean()))
        
        # Bin-wise computation
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        calibration = 0.0
        refinement = 0.0
        n_samples = len(predictions)
        
        for i in range(n_bins):
            in_bin = (predictions > bin_boundaries[i]) & (predictions <= bin_boundaries[i + 1])
            n_bin = in_bin.sum()
            
            if n_bin > 0:
                bin_accuracy = labels[in_bin].mean()
                bin_confidence = predictions[in_bin].mean()
                
                # Calibration component
                calibration += n_bin * (bin_confidence - bin_accuracy) ** 2
                
                # Refinement component
                refinement += n_bin * bin_accuracy * (1 - bin_accuracy)
        
        calibration /= n_samples
        refinement /= n_samples
        
        return {
            'brier_score': bs,
            'calibration': calibration,
            'refinement': refinement,
            'uncertainty': uncertainty,
        }
