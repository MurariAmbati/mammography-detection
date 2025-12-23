"""
Main Mammography Network
========================

Multi-head architecture designed for small-data regime:

Shared CNN Encoder
│
├─ Head A: Malignancy Risk (sigmoid)
├─ Head B: Abnormality Type (softmax, 6 classes)
├─ Head C: CAM Localization Map
└─ Head D: Uncertainty Estimation

Key design principles:
- Multi-task learning imposes biological inductive bias
- Shared encoder learns robust features
- Individual heads specialize for each task
- Dropout enables MC uncertainty estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Any

from .backbone import get_backbone
from .heads import MultiTaskHead


@dataclass
class MammographyNetOutput:
    """Output container for MammographyNet"""
    # Malignancy prediction
    malignancy_logits: torch.Tensor
    malignancy_prob: torch.Tensor
    
    # Abnormality classification
    abnormality_logits: torch.Tensor
    abnormality_prob: torch.Tensor
    
    # Localization
    cam: torch.Tensor
    attention: torch.Tensor
    
    # Uncertainty
    uncertainty_mean: torch.Tensor
    uncertainty_var: torch.Tensor
    
    # Density (auxiliary)
    density_logits: torch.Tensor
    density_prob: torch.Tensor
    
    # Features for downstream use
    features: torch.Tensor
    spatial_features: torch.Tensor
    
    def to_dict(self) -> Dict[str, torch.Tensor]:
        """Convert to dictionary"""
        return {
            'malignancy_logits': self.malignancy_logits,
            'malignancy_prob': self.malignancy_prob,
            'abnormality_logits': self.abnormality_logits,
            'abnormality_prob': self.abnormality_prob,
            'cam': self.cam,
            'attention': self.attention,
            'uncertainty_mean': self.uncertainty_mean,
            'uncertainty_var': self.uncertainty_var,
            'density_logits': self.density_logits,
            'density_prob': self.density_prob,
            'features': self.features,
            'spatial_features': self.spatial_features,
        }


class MammographyNet(nn.Module):
    """
    Main mammography detection network.
    
    Architecture:
    1. Pretrained backbone (ResNet-18/34 or ConvNeXt-Tiny)
    2. Multi-task prediction heads
    3. Optional asymmetry module for paired breasts
    
    This is NOT a cancer detector - it's a screening triage system
    that outputs risk scores, localization, and uncertainty.
    """
    
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_layers: int = 4,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
        num_abnormality_classes: int = 6,
        num_density_classes: int = 3,
        image_size: Tuple[int, int] = (512, 512),
    ):
        super().__init__()
        
        self.image_size = image_size
        
        # Backbone encoder
        self.backbone = get_backbone(
            backbone_type=backbone,
            pretrained=pretrained,
            freeze_layers=freeze_layers,
        )
        
        # Get feature dimensions from backbone
        feature_dim = self.backbone.feature_dim
        
        # Determine spatial feature channels
        # This depends on the backbone architecture
        spatial_channels = self._get_spatial_channels(backbone)
        
        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        # Multi-task heads
        self.heads = MultiTaskHead(
            in_features=hidden_dim,
            spatial_channels=spatial_channels,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            num_abnormality_classes=num_abnormality_classes,
            num_density_classes=num_density_classes,
            target_size=image_size,
        )
    
    def _get_spatial_channels(self, backbone: str) -> int:
        """Get number of channels in spatial feature map"""
        spatial_channels_map = {
            'resnet18': 256,   # After layer3
            'resnet34': 256,
            'resnet50': 1024,
            'convnext_tiny': 384,
            'efficientnet_b0': 112,
        }
        return spatial_channels_map.get(backbone, 256)
    
    def forward(
        self,
        x: torch.Tensor,
        density: Optional[torch.Tensor] = None,
    ) -> MammographyNetOutput:
        """
        Forward pass.
        
        Args:
            x: Input mammogram (B, 1, H, W)
            density: Optional tissue density labels (B,) for conditioning
            
        Returns:
            MammographyNetOutput with all predictions
        """
        # Get features from backbone
        features, spatial_features = self.backbone(x, return_spatial=True)
        
        # Project features
        projected_features = self.feature_proj(features)
        
        # Get predictions from all heads
        head_outputs = self.heads(
            projected_features,
            spatial_features,
            density=density,
        )
        
        return MammographyNetOutput(
            malignancy_logits=head_outputs['malignancy_logits'],
            malignancy_prob=head_outputs['malignancy_prob'],
            abnormality_logits=head_outputs['abnormality_logits'],
            abnormality_prob=head_outputs['abnormality_prob'],
            cam=head_outputs['cam'],
            attention=head_outputs['attention'],
            uncertainty_mean=head_outputs['uncertainty_mean'],
            uncertainty_var=head_outputs['uncertainty_var'],
            density_logits=head_outputs['density_logits'],
            density_prob=head_outputs['density_prob'],
            features=projected_features,
            spatial_features=spatial_features,
        )
    
    def get_cam_target_layer(self) -> nn.Module:
        """Get target layer for external CAM computation (e.g., GradCAM)"""
        return self.backbone.get_cam_target_layer()
    
    def freeze_backbone(self):
        """Freeze all backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_parameter_groups(self, lr: float = 1e-4) -> list:
        """
        Get parameter groups with different learning rates.
        Backbone uses lower LR than heads.
        """
        return [
            {'params': self.backbone.parameters(), 'lr': lr * 0.1},
            {'params': self.feature_proj.parameters(), 'lr': lr},
            {'params': self.heads.parameters(), 'lr': lr},
        ]


class MammographyNetWithAsymmetry(nn.Module):
    """
    Extended network that processes paired breasts for asymmetry analysis.
    
    Asymmetry is a key diagnostic feature:
    - Architectural distortion often presents asymmetrically
    - Spiculated masses may only appear in one breast
    - Comparing left/right helps identify subtle abnormalities
    """
    
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_layers: int = 4,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
        num_abnormality_classes: int = 6,
        num_density_classes: int = 3,
        image_size: Tuple[int, int] = (512, 512),
    ):
        super().__init__()
        
        # Shared backbone for both breasts
        self.backbone = get_backbone(
            backbone_type=backbone,
            pretrained=pretrained,
            freeze_layers=freeze_layers,
        )
        
        feature_dim = self.backbone.feature_dim
        spatial_channels = self._get_spatial_channels(backbone)
        
        # Feature projection (shared)
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        # Asymmetry module
        self.asymmetry_module = AsymmetryModule(
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim // 2,
        )
        
        # Multi-task heads (per breast)
        self.heads = MultiTaskHead(
            in_features=hidden_dim,
            spatial_channels=spatial_channels,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            num_abnormality_classes=num_abnormality_classes,
            num_density_classes=num_density_classes,
            target_size=image_size,
        )
        
        # Patient-level malignancy head (uses asymmetry features)
        self.patient_malignancy_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
        )
    
    def _get_spatial_channels(self, backbone: str) -> int:
        spatial_channels_map = {
            'resnet18': 256,
            'resnet34': 256,
            'resnet50': 1024,
            'convnext_tiny': 384,
            'efficientnet_b0': 112,
        }
        return spatial_channels_map.get(backbone, 256)
    
    def forward(
        self,
        left_image: torch.Tensor,
        right_image: torch.Tensor,
        left_density: Optional[torch.Tensor] = None,
        right_density: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass for paired breasts.
        
        Args:
            left_image: Left breast mammogram (B, 1, H, W)
            right_image: Right breast mammogram (B, 1, H, W)
            left_density: Optional density for left breast
            right_density: Optional density for right breast
            
        Returns:
            Dict with predictions for both breasts and patient-level
        """
        # Process both breasts through shared backbone
        left_features, left_spatial = self.backbone(left_image, return_spatial=True)
        right_features, right_spatial = self.backbone(right_image, return_spatial=True)
        
        # Project features
        left_proj = self.feature_proj(left_features)
        right_proj = self.feature_proj(right_features)
        
        # Compute asymmetry features
        asymmetry_features, asymmetry_score = self.asymmetry_module(
            left_proj, right_proj
        )
        
        # Get per-breast predictions
        left_outputs = self.heads(left_proj, left_spatial, left_density)
        right_outputs = self.heads(right_proj, right_spatial, right_density)
        
        # Patient-level malignancy (combines both breasts + asymmetry)
        combined_features = torch.cat([
            left_proj, right_proj, asymmetry_features
        ], dim=-1)
        patient_malignancy_logits = self.patient_malignancy_head(combined_features)
        
        return {
            'left': left_outputs,
            'right': right_outputs,
            'asymmetry_features': asymmetry_features,
            'asymmetry_score': asymmetry_score,
            'patient_malignancy_logits': patient_malignancy_logits,
            'patient_malignancy_prob': torch.sigmoid(patient_malignancy_logits),
        }


class AsymmetryModule(nn.Module):
    """
    Module for computing asymmetry between left and right breasts.
    
    Computes:
    - Feature difference (L - R)
    - Feature similarity (cosine)
    - Learned asymmetry representation
    """
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        
        # Process difference
        self.diff_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Asymmetry score predictor
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim // 2),  # +1 for cosine similarity
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute asymmetry features.
        
        Args:
            left_features: Left breast features (B, D)
            right_features: Right breast features (B, D)
            
        Returns:
            asymmetry_features: Learned asymmetry representation (B, hidden_dim)
            asymmetry_score: Scalar asymmetry score (B, 1)
        """
        # Compute difference
        diff = left_features - right_features
        diff_encoded = self.diff_encoder(diff)
        
        # Cosine similarity
        cos_sim = F.cosine_similarity(left_features, right_features, dim=-1, eps=1e-8)
        cos_sim = cos_sim.unsqueeze(-1)
        
        # Asymmetry score
        score_input = torch.cat([diff_encoded, cos_sim], dim=-1)
        asymmetry_score = self.score_head(score_input)
        
        return diff_encoded, asymmetry_score


def create_model(config) -> MammographyNet:
    """
    Factory function to create model from config.
    
    Args:
        config: MIASConfig or ModelConfig object
        
    Returns:
        MammographyNet instance
    """
    if hasattr(config, 'model'):
        model_config = config.model
    else:
        model_config = config
    
    return MammographyNet(
        backbone=model_config.backbone,
        pretrained=model_config.pretrained,
        freeze_layers=model_config.freeze_layers,
        hidden_dim=model_config.hidden_dim,
        dropout_rate=model_config.dropout_rate,
        num_abnormality_classes=model_config.num_abnormality_classes,
        num_density_classes=model_config.num_density_classes,
        image_size=config.data.image_size if hasattr(config, 'data') else (512, 512),
    )


def create_paired_model(config) -> MammographyNetWithAsymmetry:
    """
    Factory function to create paired model with asymmetry.
    
    Args:
        config: MIASConfig object
        
    Returns:
        MammographyNetWithAsymmetry instance
    """
    if hasattr(config, 'model'):
        model_config = config.model
    else:
        model_config = config
    
    return MammographyNetWithAsymmetry(
        backbone=model_config.backbone,
        pretrained=model_config.pretrained,
        freeze_layers=model_config.freeze_layers,
        hidden_dim=model_config.hidden_dim,
        dropout_rate=model_config.dropout_rate,
        num_abnormality_classes=model_config.num_abnormality_classes,
        num_density_classes=model_config.num_density_classes,
        image_size=config.data.image_size if hasattr(config, 'data') else (512, 512),
    )
