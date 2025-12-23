"""
Uncertainty Estimation Module
=============================

Mandatory for screening: model must know when to abstain.
In screening, false reassurance is worse than false alarm.

Implements:
1. Monte Carlo Dropout for epistemic uncertainty
2. Heteroscedastic uncertainty for aleatoric uncertainty
3. Combined uncertainty estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict, Optional
import numpy as np


class MCDropout(nn.Module):
    """
    Monte Carlo Dropout module.
    
    Enables dropout at inference time for uncertainty estimation.
    """
    
    def __init__(self, p: float = 0.3):
        super().__init__()
        self.p = p
        self._mc_enabled = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mc_enabled or self.training:
            return F.dropout(x, p=self.p, training=True)
        return x
    
    def enable_mc(self):
        """Enable MC dropout for inference"""
        self._mc_enabled = True
    
    def disable_mc(self):
        """Disable MC dropout"""
        self._mc_enabled = False


def enable_mc_dropout(model: nn.Module):
    """
    Enable MC dropout for all dropout layers in model.
    
    Args:
        model: PyTorch model
    """
    for module in model.modules():
        if isinstance(module, MCDropout):
            module.enable_mc()
        elif isinstance(module, nn.Dropout):
            module.training = True


def disable_mc_dropout(model: nn.Module):
    """
    Disable MC dropout for all layers.
    
    Args:
        model: PyTorch model
    """
    for module in model.modules():
        if isinstance(module, MCDropout):
            module.disable_mc()
        elif isinstance(module, nn.Dropout):
            module.training = False


@torch.no_grad()
def compute_uncertainty(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int = 30,
    density: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute uncertainty using Monte Carlo Dropout.
    
    Args:
        model: Trained model with dropout
        x: Input tensor (B, 1, H, W)
        n_samples: Number of MC samples
        density: Optional density labels
        
    Returns:
        Dict with:
            - mean: Mean prediction
            - std: Standard deviation (uncertainty)
            - predictive_entropy: Entropy of mean prediction
            - mutual_information: Epistemic uncertainty
            - samples: All MC samples
    """
    model.eval()
    enable_mc_dropout(model)
    
    samples = []
    
    for _ in range(n_samples):
        output = model(x, density=density)
        samples.append(output.malignancy_prob)
    
    # Stack samples: (n_samples, B, 1)
    samples = torch.stack(samples, dim=0)
    
    # Mean prediction
    mean = samples.mean(dim=0)
    
    # Standard deviation (epistemic uncertainty proxy)
    std = samples.std(dim=0)
    
    # Predictive entropy: H[E[p(y|x,w)]]
    # Entropy of the mean prediction
    predictive_entropy = compute_binary_entropy(mean)
    
    # Expected entropy: E[H[p(y|x,w)]]
    # Average entropy across samples
    sample_entropies = compute_binary_entropy(samples)
    expected_entropy = sample_entropies.mean(dim=0)
    
    # Mutual information (epistemic uncertainty)
    # MI = H[E[p]] - E[H[p]]
    mutual_information = predictive_entropy - expected_entropy
    
    disable_mc_dropout(model)
    
    return {
        'mean': mean,
        'std': std,
        'predictive_entropy': predictive_entropy,
        'expected_entropy': expected_entropy,
        'mutual_information': mutual_information,
        'samples': samples,
    }


def compute_binary_entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute binary entropy.
    
    H(p) = -p*log(p) - (1-p)*log(1-p)
    
    Args:
        p: Probability tensor
        eps: Small value for numerical stability
        
    Returns:
        Entropy tensor (same shape as input)
    """
    p = torch.clamp(p, eps, 1 - eps)
    return -p * torch.log(p) - (1 - p) * torch.log(1 - p)


class UncertaintyEstimator:
    """
    High-level uncertainty estimation interface.
    
    Combines:
    - MC Dropout (epistemic uncertainty)
    - Model's uncertainty head (aleatoric uncertainty)
    - Calibrated confidence intervals
    """
    
    def __init__(
        self,
        model: nn.Module,
        n_mc_samples: int = 30,
        calibration_temperature: float = 1.0,
    ):
        self.model = model
        self.n_mc_samples = n_mc_samples
        self.calibration_temperature = calibration_temperature
    
    @torch.no_grad()
    def estimate(
        self,
        x: torch.Tensor,
        density: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full uncertainty estimation.
        
        Args:
            x: Input tensor (B, 1, H, W)
            density: Optional density labels
            
        Returns:
            Comprehensive uncertainty estimates
        """
        # MC Dropout uncertainty
        mc_results = compute_uncertainty(
            self.model, x, self.n_mc_samples, density
        )
        
        # Get model's aleatoric uncertainty estimate
        self.model.eval()
        output = self.model(x, density=density)
        aleatoric_var = output.uncertainty_var
        
        # Total uncertainty (epistemic + aleatoric)
        epistemic_var = mc_results['std'] ** 2
        total_var = epistemic_var + aleatoric_var
        total_std = torch.sqrt(total_var)
        
        # Calibrated confidence intervals
        mean = mc_results['mean']
        
        # 95% confidence interval (approximately 2 std)
        ci_lower = torch.clamp(mean - 1.96 * total_std, 0, 1)
        ci_upper = torch.clamp(mean + 1.96 * total_std, 0, 1)
        
        return {
            # Point estimate
            'mean_prediction': mean,
            
            # Epistemic (model) uncertainty
            'epistemic_std': mc_results['std'],
            'epistemic_var': epistemic_var,
            'mutual_information': mc_results['mutual_information'],
            
            # Aleatoric (data) uncertainty
            'aleatoric_var': aleatoric_var,
            'aleatoric_std': torch.sqrt(aleatoric_var),
            
            # Total uncertainty
            'total_var': total_var,
            'total_std': total_std,
            
            # Confidence intervals
            'ci_95_lower': ci_lower,
            'ci_95_upper': ci_upper,
            
            # Entropy-based measures
            'predictive_entropy': mc_results['predictive_entropy'],
            
            # Raw samples for analysis
            'mc_samples': mc_results['samples'],
        }
    
    def is_uncertain(
        self,
        x: torch.Tensor,
        uncertainty_threshold: float = 0.15,
        density: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Check if model is uncertain about predictions.
        
        Args:
            x: Input tensor
            uncertainty_threshold: Threshold for "uncertain"
            density: Optional density labels
            
        Returns:
            Boolean tensor indicating uncertain samples
        """
        estimates = self.estimate(x, density)
        return estimates['total_std'].squeeze() > uncertainty_threshold


class DeepEnsembleUncertainty:
    """
    Deep ensemble uncertainty estimation.
    
    Uses multiple independently trained models.
    More robust than MC Dropout but computationally expensive.
    """
    
    def __init__(
        self,
        models: List[nn.Module],
    ):
        self.models = models
        self.n_models = len(models)
    
    @torch.no_grad()
    def estimate(
        self,
        x: torch.Tensor,
        density: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Ensemble uncertainty estimation.
        
        Args:
            x: Input tensor
            density: Optional density labels
            
        Returns:
            Uncertainty estimates from ensemble
        """
        predictions = []
        
        for model in self.models:
            model.eval()
            output = model(x, density=density)
            predictions.append(output.malignancy_prob)
        
        # Stack: (n_models, B, 1)
        predictions = torch.stack(predictions, dim=0)
        
        # Ensemble statistics
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        # Predictive entropy
        predictive_entropy = compute_binary_entropy(mean)
        
        return {
            'mean_prediction': mean,
            'std': std,
            'predictive_entropy': predictive_entropy,
            'ensemble_predictions': predictions,
        }


class TemperatureScaling(nn.Module):
    """
    Temperature scaling for calibration.
    
    Learns a single scalar temperature that scales logits
    to produce better calibrated probabilities.
    """
    
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature"""
        return logits / self.temperature
    
    def calibrate(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 100,
    ):
        """
        Learn optimal temperature on validation set.
        
        Args:
            logits: Model logits (N,)
            labels: True labels (N,)
            lr: Learning rate
            max_iter: Maximum iterations
        """
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def closure():
            optimizer.zero_grad()
            scaled = self.forward(logits)
            loss = F.binary_cross_entropy_with_logits(scaled, labels)
            loss.backward()
            return loss
        
        optimizer.step(closure)


class DensityAwareUncertainty:
    """
    Density-aware uncertainty calibration.
    
    Dense tissue → lower sensitivity → should have higher uncertainty.
    This reflects clinical reality where dense tissue makes
    detection more difficult.
    """
    
    def __init__(
        self,
        base_estimator: UncertaintyEstimator,
        density_uncertainty_multipliers: Dict[int, float] = None,
    ):
        self.base_estimator = base_estimator
        
        # Default multipliers: dense tissue gets higher uncertainty
        self.multipliers = density_uncertainty_multipliers or {
            0: 1.0,   # FAT - easy to read
            1: 1.2,   # GLA - moderate
            2: 1.5,   # DEN - difficult
        }
    
    @torch.no_grad()
    def estimate(
        self,
        x: torch.Tensor,
        density: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Density-adjusted uncertainty estimation.
        
        Args:
            x: Input tensor
            density: Density class indices
            
        Returns:
            Adjusted uncertainty estimates
        """
        # Get base estimates
        estimates = self.base_estimator.estimate(x, density)
        
        # Apply density-based adjustment
        multipliers = torch.tensor(
            [self.multipliers.get(d.item(), 1.0) for d in density],
            device=x.device
        ).view(-1, 1)
        
        # Adjust uncertainties
        adjusted_estimates = estimates.copy()
        adjusted_estimates['total_std'] = estimates['total_std'] * multipliers
        adjusted_estimates['density_multiplier'] = multipliers
        
        # Recalculate confidence intervals
        mean = estimates['mean_prediction']
        adjusted_std = adjusted_estimates['total_std']
        
        adjusted_estimates['ci_95_lower'] = torch.clamp(mean - 1.96 * adjusted_std, 0, 1)
        adjusted_estimates['ci_95_upper'] = torch.clamp(mean + 1.96 * adjusted_std, 0, 1)
        
        return adjusted_estimates


def calibration_error(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> Tuple[float, List[float], List[float]]:
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        predictions: Predicted probabilities
        labels: True binary labels
        n_bins: Number of bins
        
    Returns:
        ece: Expected calibration error
        bin_accuracies: Accuracy per bin
        bin_confidences: Mean confidence per bin
    """
    predictions = predictions.cpu().numpy().flatten()
    labels = labels.cpu().numpy().flatten()
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    ece = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = labels[in_bin].mean()
            avg_confidence_in_bin = predictions[in_bin].mean()
            
            bin_accuracies.append(accuracy_in_bin)
            bin_confidences.append(avg_confidence_in_bin)
            bin_counts.append(in_bin.sum())
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        else:
            bin_accuracies.append(0)
            bin_confidences.append((bin_lower + bin_upper) / 2)
            bin_counts.append(0)
    
    return ece, bin_accuracies, bin_confidences
