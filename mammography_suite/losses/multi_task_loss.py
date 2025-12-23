"""
Multi-Task Loss Functions
=========================

Combines losses for all tasks:
- Malignancy classification (binary)
- Abnormality type classification (6-class)
- Density classification (auxiliary)
- Uncertainty regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class MalignancyLoss(nn.Module):
    """
    Malignancy classification loss with class balancing.
    
    Handles severe class imbalance in screening data
    (typically ~10-20% malignant cases).
    """
    
    def __init__(
        self,
        pos_weight: Optional[float] = None,
        label_smoothing: float = 0.0,
        focal: bool = False,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        
        self.label_smoothing = label_smoothing
        self.focal = focal
        self.focal_gamma = focal_gamma
        
        # Positive weight for class imbalance
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor([pos_weight]))
        else:
            self.pos_weight = None
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute malignancy loss.
        
        Args:
            logits: Predicted logits (B, 1)
            targets: Binary targets (B,) or (B, 1)
            
        Returns:
            Loss scalar
        """
        # Ensure correct shapes
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        if self.focal:
            return self._focal_loss(logits, targets)
        else:
            return F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=self.pos_weight
            )
    
    def _focal_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Focal loss for hard example mining"""
        probs = torch.sigmoid(logits)
        
        # pt = p if y=1, (1-p) if y=0
        pt = targets * probs + (1 - targets) * (1 - probs)
        
        # Focal weight
        focal_weight = (1 - pt) ** self.focal_gamma
        
        # BCE loss
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Apply focal weight
        loss = focal_weight * bce
        
        # Apply pos_weight if provided
        if self.pos_weight is not None:
            weight = targets * self.pos_weight + (1 - targets)
            loss = loss * weight
        
        return loss.mean()


class AbnormalityLoss(nn.Module):
    """
    Abnormality type classification loss.
    
    6-class classification:
    CALC, CIRC, SPIC, MISC, ARCH, ASYM
    """
    
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        ignore_normal: bool = True,
    ):
        super().__init__()
        
        self.label_smoothing = label_smoothing
        self.ignore_normal = ignore_normal
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute abnormality classification loss.
        
        Args:
            logits: Predicted logits (B, num_classes)
            targets: Class indices (B,)
            mask: Optional mask for samples with abnormality
            
        Returns:
            Loss scalar
        """
        if mask is None:
            # Create mask: only compute loss for abnormal samples
            if self.ignore_normal:
                mask = targets >= 0
            else:
                mask = torch.ones_like(targets, dtype=torch.bool)
        
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        # Filter valid samples
        valid_logits = logits[mask]
        valid_targets = targets[mask]
        
        # Clamp targets to valid range
        valid_targets = torch.clamp(valid_targets, 0, logits.size(1) - 1)
        
        return F.cross_entropy(
            valid_logits,
            valid_targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )


class DensityLoss(nn.Module):
    """
    Auxiliary density classification loss.
    
    Helps learn robust features and enables subgroup analysis.
    """
    
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute density classification loss.
        
        Args:
            logits: Predicted logits (B, num_classes)
            targets: Class indices (B,)
            
        Returns:
            Loss scalar
        """
        return F.cross_entropy(logits, targets, weight=self.class_weights)


class UncertaintyLoss(nn.Module):
    """
    Loss for uncertainty estimation (heteroscedastic).
    
    Regularizes the predicted variance to prevent collapse
    while encouraging accurate mean predictions.
    """
    
    def __init__(
        self,
        variance_weight: float = 0.1,
        min_variance: float = 1e-6,
    ):
        super().__init__()
        self.variance_weight = variance_weight
        self.min_variance = min_variance
    
    def forward(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Gaussian negative log-likelihood loss.
        
        NLL = 0.5 * [log(var) + (y - mean)^2 / var]
        
        Args:
            mean: Predicted mean (B, 1)
            variance: Predicted variance (B, 1)
            targets: True values (B,) or (B, 1)
            
        Returns:
            Loss scalar
        """
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        
        # Ensure minimum variance
        variance = torch.clamp(variance, min=self.min_variance)
        
        # Gaussian NLL
        nll = 0.5 * (torch.log(variance) + (targets - mean) ** 2 / variance)
        
        # Regularization to prevent variance collapse/explosion
        var_reg = self.variance_weight * (torch.log(variance) ** 2).mean()
        
        return nll.mean() + var_reg


class MultiTaskLoss(nn.Module):
    """
    Combined multi-task loss function.
    
    Combines:
    - Malignancy loss (primary)
    - Abnormality loss
    - CAM alignment loss
    - Density loss (auxiliary)
    - Uncertainty loss
    
    With learnable or fixed task weights.
    """
    
    def __init__(
        self,
        malignancy_weight: float = 1.0,
        abnormality_weight: float = 0.5,
        cam_weight: float = 0.3,
        density_weight: float = 0.2,
        uncertainty_weight: float = 0.1,
        pos_weight: Optional[float] = None,
        learnable_weights: bool = False,
    ):
        super().__init__()
        
        # Individual losses
        self.malignancy_loss = MalignancyLoss(pos_weight=pos_weight, focal=True)
        self.abnormality_loss = AbnormalityLoss()
        self.density_loss = DensityLoss()
        self.uncertainty_loss = UncertaintyLoss()
        
        # Task weights
        self.learnable_weights = learnable_weights
        
        if learnable_weights:
            # Learnable log-weights (uncertainty weighting)
            self.log_weights = nn.ParameterDict({
                'malignancy': nn.Parameter(torch.log(torch.tensor(malignancy_weight))),
                'abnormality': nn.Parameter(torch.log(torch.tensor(abnormality_weight))),
                'cam': nn.Parameter(torch.log(torch.tensor(cam_weight))),
                'density': nn.Parameter(torch.log(torch.tensor(density_weight))),
                'uncertainty': nn.Parameter(torch.log(torch.tensor(uncertainty_weight))),
            })
        else:
            self.weights = {
                'malignancy': malignancy_weight,
                'abnormality': abnormality_weight,
                'cam': cam_weight,
                'density': density_weight,
                'uncertainty': uncertainty_weight,
            }
    
    def get_weights(self) -> Dict[str, float]:
        """Get current task weights"""
        if self.learnable_weights:
            return {k: torch.exp(v).item() for k, v in self.log_weights.items()}
        return self.weights
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        cam_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined multi-task loss.
        
        Args:
            outputs: Model outputs dict
            labels: Labels dict
            cam_loss: Pre-computed CAM alignment loss
            
        Returns:
            Dict with individual and total losses
        """
        losses = {}
        
        # Get weights
        if self.learnable_weights:
            weights = {k: torch.exp(v) for k, v in self.log_weights.items()}
            # Add weight regularization
            weight_reg = sum(v for v in self.log_weights.values())
        else:
            weights = {k: torch.tensor(v, device=outputs['malignancy_logits'].device)
                      for k, v in self.weights.items()}
            weight_reg = 0.0
        
        # Malignancy loss
        losses['malignancy'] = self.malignancy_loss(
            outputs['malignancy_logits'],
            labels['malignancy']
        )
        
        # Abnormality loss
        if 'abnormality_logits' in outputs and 'abnormality' in labels:
            has_abnormality = labels.get('has_abnormality', labels['malignancy'] > 0)
            losses['abnormality'] = self.abnormality_loss(
                outputs['abnormality_logits'],
                labels['abnormality'],
                mask=has_abnormality > 0.5
            )
        else:
            losses['abnormality'] = torch.tensor(0.0, device=outputs['malignancy_logits'].device)
        
        # CAM alignment loss (passed from external computation)
        if cam_loss is not None:
            losses['cam'] = cam_loss
        else:
            losses['cam'] = torch.tensor(0.0, device=outputs['malignancy_logits'].device)
        
        # Density loss
        if 'density_logits' in outputs and 'density' in labels:
            losses['density'] = self.density_loss(
                outputs['density_logits'],
                labels['density']
            )
        else:
            losses['density'] = torch.tensor(0.0, device=outputs['malignancy_logits'].device)
        
        # Uncertainty loss
        if 'uncertainty_mean' in outputs and 'uncertainty_var' in outputs:
            losses['uncertainty'] = self.uncertainty_loss(
                outputs['uncertainty_mean'],
                outputs['uncertainty_var'],
                labels['malignancy']
            )
        else:
            losses['uncertainty'] = torch.tensor(0.0, device=outputs['malignancy_logits'].device)
        
        # Weighted combination
        total = (
            weights['malignancy'] * losses['malignancy'] +
            weights['abnormality'] * losses['abnormality'] +
            weights['cam'] * losses['cam'] +
            weights['density'] * losses['density'] +
            weights['uncertainty'] * losses['uncertainty']
        )
        
        # Add weight regularization for learnable weights
        if self.learnable_weights:
            total = total + 0.01 * weight_reg
        
        losses['total'] = total
        
        return losses


class AsymmetryLoss(nn.Module):
    """
    Loss for asymmetry-aware model.
    
    Combines per-breast losses with patient-level loss.
    """
    
    def __init__(
        self,
        breast_weight: float = 0.5,
        patient_weight: float = 0.5,
        asymmetry_weight: float = 0.2,
    ):
        super().__init__()
        
        self.breast_weight = breast_weight
        self.patient_weight = patient_weight
        self.asymmetry_weight = asymmetry_weight
        
        self.malignancy_loss = MalignancyLoss(focal=True)
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute asymmetry-aware loss.
        
        Args:
            outputs: Model outputs (left, right, patient-level)
            labels: Labels dict
            
        Returns:
            Dict with losses
        """
        losses = {}
        
        # Per-breast malignancy loss
        left_loss = self.malignancy_loss(
            outputs['left']['malignancy_logits'],
            labels['left_malignancy']
        )
        right_loss = self.malignancy_loss(
            outputs['right']['malignancy_logits'],
            labels['right_malignancy']
        )
        losses['breast'] = 0.5 * (left_loss + right_loss)
        
        # Patient-level loss
        losses['patient'] = self.malignancy_loss(
            outputs['patient_malignancy_logits'],
            labels['patient_malignancy']
        )
        
        # Asymmetry regularization
        # Encourage asymmetry score to be high when breasts differ
        breast_diff = torch.abs(
            labels['left_malignancy'] - labels['right_malignancy']
        ).unsqueeze(1)
        asymmetry_score = outputs['asymmetry_score']
        losses['asymmetry'] = F.binary_cross_entropy(
            asymmetry_score,
            breast_diff.float()
        )
        
        # Total
        losses['total'] = (
            self.breast_weight * losses['breast'] +
            self.patient_weight * losses['patient'] +
            self.asymmetry_weight * losses['asymmetry']
        )
        
        return losses
