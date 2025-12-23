"""
CNN Backbone Networks
=====================

Provides pretrained backbone encoders for mammography.
Designed for small-data regime with transfer learning.

Options:
- ResNet-18 (default, good for MIAS scale)
- ResNet-34
- ConvNeXt-Tiny (modern alternative)
"""

import torch
import torch.nn as nn
from enum import Enum
from typing import Tuple, Optional
import torchvision.models as models


class BackboneType(Enum):
    """Supported backbone architectures"""
    RESNET18 = "resnet18"
    RESNET34 = "resnet34"
    RESNET50 = "resnet50"
    CONVNEXT_TINY = "convnext_tiny"
    EFFICIENTNET_B0 = "efficientnet_b0"


class BackboneWrapper(nn.Module):
    """
    Wrapper for backbone networks that:
    1. Handles single-channel input (mammograms are grayscale)
    2. Allows freezing early layers
    3. Returns both features and spatial feature maps
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        backbone_type: BackboneType,
        feature_dim: int,
        freeze_layers: int = 0,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.feature_dim = feature_dim
        
        # Modify first conv to accept single channel
        self._modify_first_conv(backbone)
        
        # Remove final classification layer
        self.features, self.spatial_features = self._extract_feature_layers(backbone)
        
        # Freeze early layers if specified
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        # Global pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
    
    def _modify_first_conv(self, backbone: nn.Module):
        """Modify first conv layer to accept 1 channel instead of 3"""
        if hasattr(backbone, 'conv1'):
            # ResNet style
            old_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                1, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None
            )
            # Initialize with mean of RGB weights
            with torch.no_grad():
                backbone.conv1.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
                
        elif hasattr(backbone, 'features') and hasattr(backbone.features[0], 'weight'):
            # ConvNeXt / EfficientNet style
            if isinstance(backbone.features[0], nn.Conv2d):
                old_conv = backbone.features[0]
            elif hasattr(backbone.features[0], '0'):
                old_conv = backbone.features[0][0]
            else:
                return
            
            new_conv = nn.Conv2d(
                1, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None
            )
            with torch.no_grad():
                new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
            
            if isinstance(backbone.features[0], nn.Conv2d):
                backbone.features[0] = new_conv
            else:
                backbone.features[0][0] = new_conv
    
    def _extract_feature_layers(self, backbone: nn.Module) -> Tuple[nn.Module, nn.Module]:
        """Extract feature extraction layers without classification head"""
        if self.backbone_type in [BackboneType.RESNET18, BackboneType.RESNET34, BackboneType.RESNET50]:
            # ResNet: everything except avgpool and fc
            features = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            # Last spatial layer for CAM
            spatial_features = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
            )
            return features, spatial_features
            
        elif self.backbone_type == BackboneType.CONVNEXT_TINY:
            # ConvNeXt
            features = backbone.features
            spatial_features = nn.Sequential(*list(backbone.features.children())[:-1])
            return features, spatial_features
            
        elif self.backbone_type == BackboneType.EFFICIENTNET_B0:
            # EfficientNet
            features = backbone.features
            spatial_features = nn.Sequential(*list(backbone.features.children())[:-2])
            return features, spatial_features
        
        raise ValueError(f"Unsupported backbone: {self.backbone_type}")
    
    def _freeze_layers(self, num_layers: int):
        """Freeze first N layers of the backbone"""
        layers = list(self.features.children())
        
        for i, layer in enumerate(layers[:num_layers]):
            for param in layer.parameters():
                param.requires_grad = False
    
    def forward(
        self, 
        x: torch.Tensor,
        return_spatial: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, 1, H, W)
            return_spatial: Whether to return spatial features for CAM
            
        Returns:
            features: Global features (B, feature_dim)
            spatial: Spatial feature map (B, C, H', W') if return_spatial
        """
        # Get spatial features for CAM
        spatial = None
        if return_spatial:
            spatial = self.spatial_features(x)
        
        # Get final features
        feature_maps = self.features(x)
        
        # Global pooling
        features = self.pool(feature_maps).flatten(1)
        
        return features, spatial
    
    def get_cam_target_layer(self) -> nn.Module:
        """Get target layer for CAM computation"""
        # Return the last convolutional layer
        if self.backbone_type in [BackboneType.RESNET18, BackboneType.RESNET34, BackboneType.RESNET50]:
            return list(self.features.children())[-1]  # layer4
        else:
            return list(self.features.children())[-1]


def get_backbone(
    backbone_type: str = "resnet18",
    pretrained: bool = True,
    freeze_layers: int = 0,
) -> BackboneWrapper:
    """
    Get backbone network for mammography.
    
    Args:
        backbone_type: Type of backbone (resnet18, resnet34, convnext_tiny, etc.)
        pretrained: Whether to use ImageNet pretrained weights
        freeze_layers: Number of initial layers to freeze
        
    Returns:
        BackboneWrapper with feature extraction capabilities
    """
    backbone_type = BackboneType(backbone_type.lower())
    
    # Feature dimensions for each backbone
    feature_dims = {
        BackboneType.RESNET18: 512,
        BackboneType.RESNET34: 512,
        BackboneType.RESNET50: 2048,
        BackboneType.CONVNEXT_TINY: 768,
        BackboneType.EFFICIENTNET_B0: 1280,
    }
    
    # Load pretrained backbone
    weights = "IMAGENET1K_V1" if pretrained else None
    
    if backbone_type == BackboneType.RESNET18:
        backbone = models.resnet18(weights=weights)
    elif backbone_type == BackboneType.RESNET34:
        backbone = models.resnet34(weights=weights)
    elif backbone_type == BackboneType.RESNET50:
        backbone = models.resnet50(weights=weights)
    elif backbone_type == BackboneType.CONVNEXT_TINY:
        backbone = models.convnext_tiny(weights=weights)
    elif backbone_type == BackboneType.EFFICIENTNET_B0:
        backbone = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone_type}")
    
    return BackboneWrapper(
        backbone=backbone,
        backbone_type=backbone_type,
        feature_dim=feature_dims[backbone_type],
        freeze_layers=freeze_layers,
    )


class FeatureProjector(nn.Module):
    """
    Projects backbone features to desired dimension.
    Used when combining features from multiple sources.
    """
    
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        self.projector = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)
