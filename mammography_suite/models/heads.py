"""
Multi-Task Prediction Heads
===========================

Implements specialized heads for each task:
- Head A: Malignancy Risk (sigmoid)
- Head B: Abnormality Type (softmax, 6 classes)
- Head C: CAM Localization Map
- Head D: Uncertainty Estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MalignancyHead(nn.Module):
    """
    Head A: Malignancy Risk Prediction
    
    Outputs:
    - P(malignant): Probability of malignancy
    - Risk score: Calibrated risk assessment
    
    Includes dropout for MC uncertainty estimation.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
        use_density_conditioning: bool = True,
        num_density_classes: int = 3,
    ):
        super().__init__()
        
        self.use_density_conditioning = use_density_conditioning
        self.density_dim = 32
        
        # Density embedding for conditioning
        if use_density_conditioning:
            self.density_embedding = nn.Embedding(num_density_classes, self.density_dim)
            head_in_features = in_features + self.density_dim
        else:
            head_in_features = in_features
        
        self.in_features = in_features  # Store original feature dim
        
        # MLP head with dropout for uncertainty
        self.head = nn.Sequential(
            nn.Linear(head_in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Temperature parameter for calibration
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(
        self,
        features: torch.Tensor,
        density: Optional[torch.Tensor] = None,
        apply_sigmoid: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            features: Backbone features (B, feature_dim)
            density: Tissue density indices (B,) - optional
            apply_sigmoid: Whether to apply sigmoid (False for BCEWithLogitsLoss)
            
        Returns:
            Malignancy probability (B, 1)
        """
        if self.use_density_conditioning:
            if density is not None:
                density_emb = self.density_embedding(density)
            else:
                # Use zero embedding when density not provided
                batch_size = features.size(0)
                density_emb = torch.zeros(batch_size, self.density_dim, device=features.device)
            features = torch.cat([features, density_emb], dim=-1)
        
        logits = self.head(features)
        
        # Temperature scaling for calibration
        logits = logits / self.temperature
        
        if apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


class AbnormalityHead(nn.Module):
    """
    Head B: Abnormality Type Classification
    
    6-class classification:
    - CALC: Calcification
    - CIRC: Well-defined/circumscribed masses
    - SPIC: Spiculated masses
    - MISC: Other, ill-defined masses
    - ARCH: Architectural distortion
    - ASYM: Asymmetry
    
    Clinical relevance: Different types have different malignancy rates.
    """
    
    def __init__(
        self,
        in_features: int,
        num_classes: int = 6,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        
        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        )
    
    def forward(
        self,
        features: torch.Tensor,
        apply_softmax: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            features: Backbone features (B, feature_dim)
            apply_softmax: Whether to apply softmax
            
        Returns:
            Class logits or probabilities (B, num_classes)
        """
        logits = self.head(features)
        
        if apply_softmax:
            return F.softmax(logits, dim=-1)
        return logits


class CAMHead(nn.Module):
    """
    Head C: Class Activation Map for Localization
    
    Generates spatial attention maps that highlight lesion regions.
    Used for weakly supervised localization with (x, y, r) annotations.
    
    Implements:
    - 1x1 conv for class-specific activation
    - Spatial attention mechanism
    - Upsampling to target resolution
    """
    
    def __init__(
        self,
        in_channels: int,
        target_size: Tuple[int, int] = (512, 512),
        num_classes: int = 1,  # Binary: lesion vs no lesion
    ):
        super().__init__()
        
        self.target_size = target_size
        
        # 1x1 convolution for CAM
        self.cam_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        
        # Optional spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        
        # Learnable upsampling
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(num_classes, num_classes, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(num_classes, num_classes, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
    
    def forward(
        self,
        spatial_features: torch.Tensor,
        return_raw_cam: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            spatial_features: Spatial feature map from backbone (B, C, H', W')
            return_raw_cam: Whether to return raw CAM before upsampling
            
        Returns:
            cam: Upsampled CAM (B, 1, H, W)
            attention: Spatial attention weights (B, 1, H', W')
        """
        # Compute spatial attention
        attention = self.spatial_attention(spatial_features)
        
        # Apply attention
        attended_features = spatial_features * attention
        
        # Generate CAM
        raw_cam = self.cam_conv(attended_features)
        raw_cam = torch.relu(raw_cam)  # Only positive activations
        
        # Normalize CAM
        b, c, h, w = raw_cam.shape
        raw_cam_flat = raw_cam.view(b, c, -1)
        cam_max = raw_cam_flat.max(dim=-1, keepdim=True)[0]
        cam_max = cam_max.view(b, c, 1, 1)
        raw_cam = raw_cam / (cam_max + 1e-8)
        
        # Upsample to target size
        cam = F.interpolate(
            raw_cam,
            size=self.target_size,
            mode='bilinear',
            align_corners=False
        )
        
        if return_raw_cam:
            return cam, attention, raw_cam
        
        return cam, attention


class UncertaintyHead(nn.Module):
    """
    Head D: Uncertainty Estimation
    
    Predicts:
    - Aleatoric uncertainty (data uncertainty)
    - Can be combined with MC dropout for epistemic uncertainty
    
    Uses heteroscedastic approach: model predicts both mean and variance.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        dropout_rate: float = 0.3,
        min_variance: float = 1e-6,
    ):
        super().__init__()
        
        self.min_variance = min_variance
        
        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        # Mean prediction
        self.mean_head = nn.Linear(hidden_dim, 1)
        
        # Log-variance prediction (log for numerical stability)
        self.logvar_head = nn.Linear(hidden_dim, 1)
    
    def forward(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: Backbone features (B, feature_dim)
            
        Returns:
            mean: Predicted mean (B, 1)
            variance: Predicted variance (B, 1)
        """
        shared = self.shared(features)
        
        mean = self.mean_head(shared)
        log_var = self.logvar_head(shared)
        
        # Convert log-variance to variance with minimum
        variance = torch.exp(log_var) + self.min_variance
        
        return mean, variance
    
    def sample(
        self,
        features: torch.Tensor,
        num_samples: int = 10,
    ) -> torch.Tensor:
        """
        Sample from predicted distribution.
        
        Args:
            features: Backbone features (B, feature_dim)
            num_samples: Number of samples
            
        Returns:
            Samples (B, num_samples)
        """
        mean, variance = self.forward(features)
        std = torch.sqrt(variance)
        
        # Reparameterization trick
        eps = torch.randn(features.shape[0], num_samples, device=features.device)
        samples = mean + std * eps
        
        return samples


class DensityHead(nn.Module):
    """
    Auxiliary head for tissue density prediction.
    
    Can be used as:
    1. Auxiliary task for better feature learning
    2. Subgroup identification for calibration
    """
    
    def __init__(
        self,
        in_features: int,
        num_classes: int = 3,  # FAT, GLA, DEN
        hidden_dim: int = 128,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )
    
    def forward(
        self,
        features: torch.Tensor,
        apply_softmax: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            features: Backbone features (B, feature_dim)
            
        Returns:
            Density class logits or probabilities (B, num_classes)
        """
        logits = self.head(features)
        
        if apply_softmax:
            return F.softmax(logits, dim=-1)
        return logits


class MultiTaskHead(nn.Module):
    """
    Combined multi-task head that wraps all individual heads.
    Enables easy management and consistent forward pass.
    """
    
    def __init__(
        self,
        in_features: int,
        spatial_channels: int,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
        num_abnormality_classes: int = 6,
        num_density_classes: int = 3,
        target_size: Tuple[int, int] = (512, 512),
    ):
        super().__init__()
        
        # All heads
        self.malignancy_head = MalignancyHead(
            in_features=in_features,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            num_density_classes=num_density_classes,
        )
        
        self.abnormality_head = AbnormalityHead(
            in_features=in_features,
            num_classes=num_abnormality_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
        )
        
        self.cam_head = CAMHead(
            in_channels=spatial_channels,
            target_size=target_size,
        )
        
        self.uncertainty_head = UncertaintyHead(
            in_features=in_features,
            hidden_dim=hidden_dim // 2,
            dropout_rate=dropout_rate,
        )
        
        self.density_head = DensityHead(
            in_features=in_features,
            num_classes=num_density_classes,
            hidden_dim=hidden_dim // 2,
            dropout_rate=dropout_rate,
        )
    
    def forward(
        self,
        features: torch.Tensor,
        spatial_features: torch.Tensor,
        density: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass through all heads.
        
        Args:
            features: Global features from backbone (B, feature_dim)
            spatial_features: Spatial features for CAM (B, C, H', W')
            density: Optional density labels for conditioning
            
        Returns:
            Dict with outputs from all heads
        """
        # Malignancy prediction (with density conditioning if provided)
        malignancy_logits = self.malignancy_head(
            features, density, apply_sigmoid=False
        )
        
        # Abnormality classification
        abnormality_logits = self.abnormality_head(features)
        
        # CAM localization
        cam, attention = self.cam_head(spatial_features)
        
        # Uncertainty estimation
        uncertainty_mean, uncertainty_var = self.uncertainty_head(features)
        
        # Density prediction (auxiliary)
        density_logits = self.density_head(features)
        
        return {
            'malignancy_logits': malignancy_logits,
            'malignancy_prob': torch.sigmoid(malignancy_logits),
            'abnormality_logits': abnormality_logits,
            'abnormality_prob': F.softmax(abnormality_logits, dim=-1),
            'cam': cam,
            'attention': attention,
            'uncertainty_mean': uncertainty_mean,
            'uncertainty_var': uncertainty_var,
            'density_logits': density_logits,
            'density_prob': F.softmax(density_logits, dim=-1),
        }
