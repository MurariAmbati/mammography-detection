"""
CAM Alignment Loss for Weak Localization
========================================

MIAS gives only (x, y, radius), not bounding boxes or masks.
This module implements weak supervision losses that:
1. Penalize CAM energy outside the annotated circle
2. Encourage peak activation inside (x, y, r)

This yields pseudo-detection without segmentation masks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CAMAlignmentLoss(nn.Module):
    """
    Align CAM activations with circular lesion annotations.
    
    Loss components:
    1. Inside loss: CAM should be high inside the circle
    2. Outside loss: CAM should be low outside the circle
    3. Peak loss: Peak should be near the center
    """
    
    def __init__(
        self,
        inside_weight: float = 1.0,
        outside_weight: float = 0.5,
        peak_weight: float = 0.3,
        smoothness_weight: float = 0.1,
    ):
        super().__init__()
        
        self.inside_weight = inside_weight
        self.outside_weight = outside_weight
        self.peak_weight = peak_weight
        self.smoothness_weight = smoothness_weight
    
    def forward(
        self,
        cam: torch.Tensor,
        target_mask: torch.Tensor,
        has_lesion: torch.Tensor,
        target_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute CAM alignment loss.
        
        Args:
            cam: Predicted CAM (B, 1, H, W)
            target_mask: Circular mask from (x, y, r) annotation (B, H, W)
            has_lesion: Binary indicator for samples with localization (B,)
            target_coords: Optional (x, y, r) coordinates (B, 3)
            
        Returns:
            Combined alignment loss
        """
        # Only compute loss for samples with lesion annotation
        if has_lesion.sum() == 0:
            return torch.tensor(0.0, device=cam.device, requires_grad=True)
        
        # Filter to samples with lesions
        valid_mask = has_lesion > 0.5
        cam_valid = cam[valid_mask]
        target_valid = target_mask[valid_mask]
        
        if target_valid.dim() == 2:
            target_valid = target_valid.unsqueeze(1)
        elif target_valid.dim() == 3:
            target_valid = target_valid.unsqueeze(1)
        
        # Ensure same size
        if cam_valid.shape[-2:] != target_valid.shape[-2:]:
            target_valid = F.interpolate(
                target_valid.float(),
                size=cam_valid.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # 1. Inside loss: maximize activation inside circle
        inside_loss = self._inside_loss(cam_valid, target_valid)
        
        # 2. Outside loss: minimize activation outside circle
        outside_loss = self._outside_loss(cam_valid, target_valid)
        
        # 3. Peak loss: encourage peak near center
        if target_coords is not None:
            coords_valid = target_coords[valid_mask]
            peak_loss = self._peak_loss(cam_valid, coords_valid, cam.shape[-2:])
        else:
            peak_loss = torch.tensor(0.0, device=cam.device)
        
        # 4. Smoothness loss: encourage smooth CAM
        smoothness_loss = self._smoothness_loss(cam_valid)
        
        # Combine losses
        total = (
            self.inside_weight * inside_loss +
            self.outside_weight * outside_loss +
            self.peak_weight * peak_loss +
            self.smoothness_weight * smoothness_loss
        )
        
        return total
    
    def _inside_loss(
        self,
        cam: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Loss to maximize CAM activation inside the lesion circle.
        
        Uses soft dice-like formulation.
        """
        # Normalize CAM to [0, 1]
        cam_flat = cam.flatten(1)
        cam_norm = cam_flat / (cam_flat.max(dim=1, keepdim=True)[0] + 1e-8)
        cam_norm = cam_norm.view_as(cam)
        
        # Intersection over union style
        intersection = (cam_norm * mask).sum(dim=(1, 2, 3))
        union = mask.sum(dim=(1, 2, 3)) + 1e-8
        
        # Loss: 1 - (activation inside / total inside area)
        iou = intersection / union
        loss = 1 - iou.mean()
        
        return loss
    
    def _outside_loss(
        self,
        cam: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Loss to minimize CAM activation outside the lesion circle.
        """
        outside_mask = 1 - mask
        
        # Total activation outside
        outside_activation = (cam * outside_mask).sum(dim=(1, 2, 3))
        total_outside = outside_mask.sum(dim=(1, 2, 3)) + 1e-8
        
        # Mean activation outside (should be low)
        mean_outside = outside_activation / total_outside
        
        return mean_outside.mean()
    
    def _peak_loss(
        self,
        cam: torch.Tensor,
        coords: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Loss to encourage CAM peak near annotated center.
        
        Args:
            cam: CAM tensor (B, 1, H, W)
            coords: (x, y, r) coordinates (B, 3)
            image_size: Original image size for scaling
        """
        B, _, H, W = cam.shape
        
        # Find predicted peak location
        cam_flat = cam.flatten(2)  # (B, 1, H*W)
        peak_idx = cam_flat.argmax(dim=2)  # (B, 1)
        
        # Convert to (x, y)
        pred_y = (peak_idx // W).float()
        pred_x = (peak_idx % W).float()
        
        # Scale target coordinates to CAM size
        target_x = coords[:, 0:1] * W / image_size[1]
        target_y = coords[:, 1:2] * H / image_size[0]
        
        # Euclidean distance loss
        dist = torch.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2 + 1e-8)
        
        # Normalize by image diagonal
        diagonal = torch.sqrt(torch.tensor(H**2 + W**2, dtype=torch.float, device=cam.device))
        normalized_dist = dist / diagonal
        
        return normalized_dist.mean()
    
    def _smoothness_loss(
        self,
        cam: torch.Tensor,
    ) -> torch.Tensor:
        """
        Total variation loss for smooth CAM.
        """
        diff_x = torch.abs(cam[:, :, :, 1:] - cam[:, :, :, :-1])
        diff_y = torch.abs(cam[:, :, 1:, :] - cam[:, :, :-1, :])
        
        return diff_x.mean() + diff_y.mean()


class WeakLocalizationLoss(nn.Module):
    """
    Complete weak localization loss using point-radius annotations.
    
    Combines:
    1. CAM alignment with circular annotation
    2. Consistency between CAM and classification
    3. Background suppression
    """
    
    def __init__(
        self,
        alignment_weight: float = 1.0,
        consistency_weight: float = 0.3,
        background_weight: float = 0.2,
    ):
        super().__init__()
        
        self.alignment_weight = alignment_weight
        self.consistency_weight = consistency_weight
        self.background_weight = background_weight
        
        self.cam_alignment = CAMAlignmentLoss()
    
    def forward(
        self,
        cam: torch.Tensor,
        malignancy_pred: torch.Tensor,
        target_mask: torch.Tensor,
        has_lesion: torch.Tensor,
        malignancy_target: torch.Tensor,
        target_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute weak localization loss.
        
        Args:
            cam: Predicted CAM (B, 1, H, W)
            malignancy_pred: Malignancy probability (B, 1)
            target_mask: Circular mask (B, H, W)
            has_lesion: Binary indicator (B,)
            malignancy_target: Malignancy labels (B,)
            target_coords: (x, y, r) coordinates (B, 3)
            
        Returns:
            Combined localization loss
        """
        losses = {}
        
        # CAM alignment loss
        losses['alignment'] = self.cam_alignment(
            cam, target_mask, has_lesion, target_coords
        )
        
        # Consistency loss: CAM activation should correlate with classification
        losses['consistency'] = self._consistency_loss(
            cam, malignancy_pred, malignancy_target
        )
        
        # Background suppression for normal samples
        losses['background'] = self._background_loss(
            cam, has_lesion, malignancy_target
        )
        
        # Combine
        total = (
            self.alignment_weight * losses['alignment'] +
            self.consistency_weight * losses['consistency'] +
            self.background_weight * losses['background']
        )
        
        return total
    
    def _consistency_loss(
        self,
        cam: torch.Tensor,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        CAM-classification consistency.
        
        High malignancy prediction → should have high CAM activation
        Low malignancy prediction → should have low CAM activation
        """
        # Max CAM activation
        max_activation = cam.flatten(1).max(dim=1)[0]
        
        # Correlation with prediction
        consistency = F.mse_loss(max_activation, pred.squeeze())
        
        return consistency
    
    def _background_loss(
        self,
        cam: torch.Tensor,
        has_lesion: torch.Tensor,
        malignancy_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Suppress CAM activation for normal samples.
        
        Normal samples (no lesion, benign) should have minimal activation.
        """
        # Identify normal samples
        is_normal = (has_lesion < 0.5) & (malignancy_target < 0.5)
        
        if is_normal.sum() == 0:
            return torch.tensor(0.0, device=cam.device, requires_grad=True)
        
        # Mean activation for normal samples (should be low)
        normal_activation = cam[is_normal].mean()
        
        return normal_activation


class CircularMaskLoss(nn.Module):
    """
    Direct circular mask supervision loss.
    
    When (x, y, r) is available, creates soft circular target
    and supervises CAM to match it.
    """
    
    def __init__(
        self,
        loss_type: str = 'bce',  # 'bce', 'dice', 'focal'
        soft_target: bool = True,
        edge_sigma: float = 5.0,
    ):
        super().__init__()
        
        self.loss_type = loss_type
        self.soft_target = soft_target
        self.edge_sigma = edge_sigma
    
    def forward(
        self,
        cam: torch.Tensor,
        center_x: torch.Tensor,
        center_y: torch.Tensor,
        radius: torch.Tensor,
        has_lesion: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute circular mask supervision loss.
        
        Args:
            cam: Predicted CAM (B, 1, H, W)
            center_x, center_y: Circle centers (B,)
            radius: Circle radii (B,)
            has_lesion: Binary indicator (B,)
            
        Returns:
            Supervision loss
        """
        if has_lesion.sum() == 0:
            return torch.tensor(0.0, device=cam.device, requires_grad=True)
        
        B, _, H, W = cam.shape
        device = cam.device
        
        # Create coordinate grids
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )
        x_grid = x_grid.float()
        y_grid = y_grid.float()
        
        # Create target masks
        targets = []
        for i in range(B):
            if has_lesion[i] > 0.5:
                cx = center_x[i].float() * W / cam.shape[-1]  # Scale to CAM size
                cy = center_y[i].float() * H / cam.shape[-2]
                r = radius[i].float() * min(H, W) / min(cam.shape[-2:])
                
                # Distance from center
                dist = torch.sqrt((x_grid - cx)**2 + (y_grid - cy)**2)
                
                if self.soft_target:
                    # Soft edge using sigmoid
                    target = torch.sigmoid((r - dist) / self.edge_sigma)
                else:
                    target = (dist <= r).float()
            else:
                target = torch.zeros(H, W, device=device)
            
            targets.append(target)
        
        targets = torch.stack(targets, dim=0).unsqueeze(1)  # (B, 1, H, W)
        
        # Apply mask for valid samples
        valid = has_lesion > 0.5
        cam_valid = cam[valid]
        targets_valid = targets[valid]
        
        # Normalize CAM to [0, 1]
        cam_norm = cam_valid / (cam_valid.flatten(1).max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1) + 1e-8)
        
        # Compute loss
        if self.loss_type == 'bce':
            loss = F.binary_cross_entropy(cam_norm, targets_valid)
        elif self.loss_type == 'dice':
            loss = self._dice_loss(cam_norm, targets_valid)
        elif self.loss_type == 'focal':
            loss = self._focal_loss(cam_norm, targets_valid)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss
    
    def _dice_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        smooth: float = 1.0,
    ) -> torch.Tensor:
        """Dice loss"""
        pred_flat = pred.flatten(1)
        target_flat = target.flatten(1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2 * intersection + smooth) / (union + smooth)
        
        return 1 - dice.mean()
    
    def _focal_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        gamma: float = 2.0,
    ) -> torch.Tensor:
        """Focal loss for spatial supervision"""
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        
        pt = target * pred + (1 - target) * (1 - pred)
        focal_weight = (1 - pt) ** gamma
        
        return (focal_weight * bce).mean()


class GradCAMLoss(nn.Module):
    """
    Loss to encourage Grad-CAM to highlight lesion regions.
    
    Uses gradient-weighted CAM for better localization.
    """
    
    def __init__(
        self,
        target_layer: nn.Module,
    ):
        super().__init__()
        
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def compute_gradcam(
        self,
        model: nn.Module,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute Grad-CAM.
        
        Args:
            model: Model with target layer
            x: Input tensor
            target: Optional target class (if None, uses predicted class)
            
        Returns:
            Grad-CAM heatmap
        """
        model.eval()
        
        # Forward pass
        output = model(x)
        
        # Use malignancy logits as target
        if target is None:
            target = output.malignancy_logits
        
        # Backward pass
        model.zero_grad()
        target.sum().backward(retain_graph=True)
        
        # Compute Grad-CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam / (cam.flatten(1).max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1) + 1e-8)
        
        return cam
