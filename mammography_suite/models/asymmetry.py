"""
Asymmetry Modeling Module
=========================

MIAS provides paired breasts per patient - this is underutilized in most projects.
Asymmetry-aware modeling mimics radiologist reasoning.

Key insight: Architectural distortion and spiculated masses often
present asymmetrically between left and right breasts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict


class BreastPairEncoder(nn.Module):
    """
    Encodes left and right breasts with shared weights.
    Returns both individual and comparative features.
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        
        # Shared backbone for both breasts
        self.backbone = backbone
        self.feature_dim = feature_dim
        
        # Individual feature projector
        self.individual_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        # Joint feature projector (after concatenation)
        self.joint_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
    
    def forward(
        self,
        left_image: torch.Tensor,
        right_image: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode both breasts.
        
        Args:
            left_image: Left breast (B, 1, H, W)
            right_image: Right breast (B, 1, H, W)
            
        Returns:
            Dict with left, right, and joint features
        """
        # Process through shared backbone
        left_features, left_spatial = self.backbone(left_image, return_spatial=True)
        right_features, right_spatial = self.backbone(right_image, return_spatial=True)
        
        # Project individual features
        left_proj = self.individual_proj(left_features)
        right_proj = self.individual_proj(right_features)
        
        # Create joint representation
        joint = torch.cat([left_proj, right_proj], dim=-1)
        joint_proj = self.joint_proj(joint)
        
        return {
            'left_features': left_proj,
            'right_features': right_proj,
            'left_spatial': left_spatial,
            'right_spatial': right_spatial,
            'joint_features': joint_proj,
        }


class AsymmetryModule(nn.Module):
    """
    Comprehensive asymmetry analysis module.
    
    Computes:
    1. Feature-level asymmetry (embedding difference)
    2. Spatial asymmetry (heatmap comparison)
    3. Learned asymmetry score
    """
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
        spatial_channels: int = 256,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # Feature asymmetry encoder
        self.feature_asymmetry = FeatureAsymmetryModule(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
        )
        
        # Spatial asymmetry encoder
        self.spatial_asymmetry = SpatialAsymmetryModule(
            in_channels=spatial_channels,
            hidden_dim=hidden_dim,
        )
        
        # Combined asymmetry head
        self.asymmetry_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
        left_spatial: Optional[torch.Tensor] = None,
        right_spatial: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute comprehensive asymmetry features.
        
        Args:
            left_features: Left breast features (B, D)
            right_features: Right breast features (B, D)
            left_spatial: Left spatial features (B, C, H, W) - optional
            right_spatial: Right spatial features (B, C, H, W) - optional
            
        Returns:
            Dict with asymmetry features and scores
        """
        # Feature-level asymmetry
        feature_asymmetry = self.feature_asymmetry(left_features, right_features)
        
        # Spatial asymmetry (if spatial features provided)
        if left_spatial is not None and right_spatial is not None:
            spatial_asymmetry = self.spatial_asymmetry(left_spatial, right_spatial)
        else:
            # Use zeros if spatial not available
            spatial_asymmetry = {
                'spatial_asymmetry_features': torch.zeros(
                    left_features.size(0), 
                    self.spatial_asymmetry.hidden_dim,
                    device=left_features.device
                ),
                'spatial_diff_map': None,
            }
        
        # Combined asymmetry score
        combined = torch.cat([
            feature_asymmetry['feature_asymmetry_repr'],
            spatial_asymmetry['spatial_asymmetry_features'],
        ], dim=-1)
        
        asymmetry_score = self.asymmetry_head(combined)
        
        return {
            'feature_asymmetry': feature_asymmetry,
            'spatial_asymmetry': spatial_asymmetry,
            'asymmetry_score': asymmetry_score,
            'combined_asymmetry_features': combined,
        }


class FeatureAsymmetryModule(nn.Module):
    """
    Computes feature-level asymmetry between breasts.
    
    Methods:
    - L1/L2 difference
    - Cosine similarity
    - Learned comparison
    """
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        
        # Difference encoder
        self.diff_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Attention-based comparison
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        
        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
    
    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute feature asymmetry.
        
        Args:
            left_features: (B, D)
            right_features: (B, D)
            
        Returns:
            Dict with asymmetry metrics
        """
        # Simple difference
        diff = left_features - right_features
        abs_diff = torch.abs(diff)
        diff_encoded = self.diff_encoder(abs_diff)
        
        # Cosine similarity (1 = identical, 0 = orthogonal)
        cos_sim = F.cosine_similarity(left_features, right_features, dim=-1, eps=1e-8)
        
        # L2 distance
        l2_dist = torch.norm(diff, p=2, dim=-1)
        
        # Attention-based comparison
        # Reshape for attention: (B, 2, D)
        pair = torch.stack([left_features, right_features], dim=1)
        attn_out, attn_weights = self.attention(pair, pair, pair)
        
        # Use attention output difference
        attn_diff = attn_out[:, 0] - attn_out[:, 1]
        
        # Combine
        combined = torch.cat([diff_encoded, attn_diff], dim=-1)
        asymmetry_repr = self.output_proj(combined)
        
        return {
            'feature_asymmetry_repr': asymmetry_repr,
            'cosine_similarity': cos_sim,
            'l2_distance': l2_dist,
            'raw_difference': diff,
            'attention_weights': attn_weights,
        }


class SpatialAsymmetryModule(nn.Module):
    """
    Computes spatial asymmetry from feature maps.
    
    Useful for detecting:
    - Localized asymmetric densities
    - One-sided masses
    - Architectural distortion patterns
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Channel reduction
        self.channel_reduce = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        
        # Spatial difference encoder
        self.diff_encoder = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        
        # Final projection
        self.output_proj = nn.Linear(hidden_dim // 4, hidden_dim)
    
    def forward(
        self,
        left_spatial: torch.Tensor,
        right_spatial: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute spatial asymmetry.
        
        Args:
            left_spatial: Left feature map (B, C, H, W)
            right_spatial: Right feature map (B, C, H, W)
            
        Returns:
            Dict with spatial asymmetry features
        """
        # Reduce channels
        left_reduced = self.channel_reduce(left_spatial)
        right_reduced = self.channel_reduce(right_spatial)
        
        # Flip right for alignment (both breasts face same direction after preprocessing)
        # So we compare corresponding regions
        right_flipped = torch.flip(right_reduced, dims=[-1])
        
        # Compute spatial difference
        spatial_diff = torch.abs(left_reduced - right_flipped)
        
        # Encode difference
        diff_encoded = self.diff_encoder(spatial_diff)
        diff_flat = diff_encoded.flatten(1)
        
        # Project to output
        asymmetry_features = self.output_proj(diff_flat)
        
        return {
            'spatial_asymmetry_features': asymmetry_features,
            'spatial_diff_map': spatial_diff,
        }


class CAMAsymmetryModule(nn.Module):
    """
    Compares CAM heatmaps between left and right breasts.
    
    Useful when lesion is present in one breast but not the other.
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),  # 2 channels: left CAM, right CAM
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        left_cam: torch.Tensor,
        right_cam: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compare CAM heatmaps.
        
        Args:
            left_cam: Left breast CAM (B, 1, H, W)
            right_cam: Right breast CAM (B, 1, H, W)
            
        Returns:
            cam_asymmetry_features: (B, hidden_dim)
            cam_asymmetry_score: (B, 1)
        """
        # Flip right CAM for alignment
        right_cam_flipped = torch.flip(right_cam, dims=[-1])
        
        # Stack CAMs
        combined = torch.cat([left_cam, right_cam_flipped], dim=1)
        
        # Encode
        features = self.encoder(combined).flatten(1)
        
        # Score
        score = self.score_head(features)
        
        return features, score


class AsymmetryAwareMalignancyHead(nn.Module):
    """
    Malignancy prediction head that incorporates asymmetry.
    
    Uses:
    - Individual breast features
    - Asymmetry features
    - Density information
    """
    
    def __init__(
        self,
        feature_dim: int,
        asymmetry_dim: int,
        hidden_dim: int = 256,
        num_density_classes: int = 3,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        
        # Density embedding
        self.density_embedding = nn.Embedding(num_density_classes, 32)
        
        # Input: left features + right features + asymmetry + density embeddings
        total_input = feature_dim * 2 + asymmetry_dim + 32 * 2
        
        self.head = nn.Sequential(
            nn.Linear(total_input, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
        asymmetry_features: torch.Tensor,
        left_density: torch.Tensor,
        right_density: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict patient-level malignancy.
        
        Args:
            left_features: Left breast features (B, D)
            right_features: Right breast features (B, D)
            asymmetry_features: Asymmetry features (B, A)
            left_density: Left breast density (B,)
            right_density: Right breast density (B,)
            
        Returns:
            Malignancy logits (B, 1)
        """
        # Embed densities
        left_dens_emb = self.density_embedding(left_density)
        right_dens_emb = self.density_embedding(right_density)
        
        # Concatenate all features
        combined = torch.cat([
            left_features,
            right_features,
            asymmetry_features,
            left_dens_emb,
            right_dens_emb,
        ], dim=-1)
        
        # Predict
        logits = self.head(combined)
        
        return logits
