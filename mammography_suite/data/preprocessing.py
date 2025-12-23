"""
Mammogram Preprocessing Pipeline
================================

Critical preprocessing steps for mammography images:
1. PGM → float32 conversion
2. Log-intensity transform (mammograms ≠ natural images)
3. CLAHE (adaptive histogram equalization)
4. Breast region extraction (Otsu + largest connected component)
5. Orientation normalization (canonical left-facing)
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class PreprocessingResult:
    """Result of preprocessing pipeline"""
    image: np.ndarray
    breast_mask: np.ndarray
    crop_bbox: Optional[Tuple[int, int, int, int]]  # x, y, w, h
    was_flipped: bool
    original_shape: Tuple[int, int]
    preprocessing_params: Dict


class MammogramPreprocessor:
    """
    Comprehensive mammogram preprocessing pipeline.
    
    Key considerations for mammograms:
    - High dynamic range → log transform
    - Significant background → breast extraction
    - Left/right variations → orientation normalization
    - Low contrast regions → CLAHE enhancement
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        use_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: Tuple[int, int] = (8, 8),
        use_log_transform: bool = True,
        normalize_orientation: bool = True,
        extract_breast: bool = True,
        pad_ratio: float = 0.02,
    ):
        self.target_size = target_size
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.use_log_transform = use_log_transform
        self.normalize_orientation = normalize_orientation
        self.extract_breast = extract_breast
        self.pad_ratio = pad_ratio
        
        # Initialize CLAHE
        if use_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_size
            )
    
    def __call__(self, image: np.ndarray, laterality: str = 'L') -> PreprocessingResult:
        """
        Full preprocessing pipeline.
        
        Args:
            image: Input mammogram (grayscale)
            laterality: 'L' for left breast, 'R' for right breast
            
        Returns:
            PreprocessingResult with processed image and metadata
        """
        original_shape = image.shape[:2]
        was_flipped = False
        crop_bbox = None
        
        # Step 1: Convert to float32
        if image.dtype != np.float32:
            if image.max() > 1:
                image = image.astype(np.float32) / (image.max() + 1e-8)
            else:
                image = image.astype(np.float32)
        
        # Step 2: Log-intensity transform
        if self.use_log_transform:
            image = self._log_transform(image)
        
        # Step 3: Breast region extraction
        breast_mask = np.ones_like(image, dtype=np.uint8) * 255
        if self.extract_breast:
            image, breast_mask, crop_bbox = self._extract_breast_region(image)
        
        # Step 4: Orientation normalization (flip right breasts)
        if self.normalize_orientation and laterality == 'R':
            image = np.fliplr(image)
            breast_mask = np.fliplr(breast_mask)
            was_flipped = True
        
        # Step 5: CLAHE enhancement
        if self.use_clahe:
            image = self._apply_clahe(image)
        
        # Step 6: Resize to target size
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        breast_mask = cv2.resize(breast_mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        # Step 7: Final normalization to [0, 1]
        image = self._normalize(image)
        
        return PreprocessingResult(
            image=image,
            breast_mask=breast_mask,
            crop_bbox=crop_bbox,
            was_flipped=was_flipped,
            original_shape=original_shape,
            preprocessing_params={
                'use_clahe': self.use_clahe,
                'use_log_transform': self.use_log_transform,
                'target_size': self.target_size,
            }
        )
    
    def _log_transform(self, image: np.ndarray) -> np.ndarray:
        """
        Apply log-intensity transform.
        
        Mammograms have high dynamic range; log transform compresses
        this range and enhances subtle density differences.
        """
        # Add small epsilon to avoid log(0)
        epsilon = 1e-8
        
        # Ensure positive values
        image = np.clip(image, 0, None)
        
        # Log transform
        image = np.log1p(image * 255) / np.log1p(255)
        
        return image
    
    def _extract_breast_region(
        self, 
        image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        """
        Extract breast region using Otsu + largest connected component.
        
        Steps:
        1. Otsu thresholding to separate foreground
        2. Morphological operations to clean
        3. Find largest connected component (the breast)
        4. Crop to bounding box with padding
        """
        # Convert to 8-bit for OpenCV operations
        img_8bit = (image * 255).astype(np.uint8)
        
        # Otsu's thresholding
        _, binary = cv2.threshold(img_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        
        # Find largest component (excluding background at label 0)
        if num_labels > 1:
            # Get areas of all components except background
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_idx = np.argmax(areas) + 1
            
            # Create mask for largest component
            breast_mask = (labels == largest_idx).astype(np.uint8) * 255
            
            # Get bounding box
            x = stats[largest_idx, cv2.CC_STAT_LEFT]
            y = stats[largest_idx, cv2.CC_STAT_TOP]
            w = stats[largest_idx, cv2.CC_STAT_WIDTH]
            h = stats[largest_idx, cv2.CC_STAT_HEIGHT]
            
            # Add padding
            pad_x = int(w * self.pad_ratio)
            pad_y = int(h * self.pad_ratio)
            
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            w = min(image.shape[1] - x, w + 2 * pad_x)
            h = min(image.shape[0] - y, h + 2 * pad_y)
            
            # Crop image and mask
            cropped_image = image[y:y+h, x:x+w]
            cropped_mask = breast_mask[y:y+h, x:x+w]
            
            return cropped_image, cropped_mask, (x, y, w, h)
        
        # Fallback: return original
        return image, binary, (0, 0, image.shape[1], image.shape[0])
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization.
        
        CLAHE enhances local contrast, crucial for detecting
        subtle calcifications and masses in dense tissue.
        """
        # Convert to 8-bit
        img_8bit = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        
        # Apply CLAHE
        enhanced = self.clahe.apply(img_8bit)
        
        # Convert back to float32
        return enhanced.astype(np.float32) / 255.0
    
    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range"""
        min_val = image.min()
        max_val = image.max()
        
        if max_val - min_val > 1e-8:
            image = (image - min_val) / (max_val - min_val)
        else:
            image = np.zeros_like(image)
        
        return image
    
    def transform_coordinates(
        self,
        x: int,
        y: int,
        radius: int,
        result: PreprocessingResult,
        original_size: Tuple[int, int]
    ) -> Tuple[int, int, int]:
        """
        Transform (x, y, radius) from original to preprocessed coordinates.
        
        This is critical for weak supervision - we need to map the
        MIAS annotations to the preprocessed image space.
        """
        orig_h, orig_w = original_size
        
        # Account for cropping
        if result.crop_bbox is not None:
            crop_x, crop_y, crop_w, crop_h = result.crop_bbox
            x = x - crop_x
            y = y - crop_y
            
            # Scale radius relative to crop
            scale = min(crop_w / orig_w, crop_h / orig_h)
        else:
            crop_w, crop_h = orig_w, orig_h
            scale = 1.0
        
        # Account for flipping
        if result.was_flipped:
            x = crop_w - x
        
        # Scale to target size
        scale_x = self.target_size[0] / crop_w
        scale_y = self.target_size[1] / crop_h
        
        new_x = int(x * scale_x)
        new_y = int(y * scale_y)
        new_radius = int(radius * min(scale_x, scale_y))
        
        return new_x, new_y, new_radius


def preprocess_mammogram(
    image_path: Path,
    laterality: str = 'L',
    target_size: Tuple[int, int] = (512, 512),
    **kwargs
) -> PreprocessingResult:
    """
    Convenience function to preprocess a single mammogram.
    
    Args:
        image_path: Path to mammogram file (PGM, PNG, etc.)
        laterality: 'L' for left, 'R' for right breast
        target_size: Output image size
        **kwargs: Additional arguments for MammogramPreprocessor
        
    Returns:
        PreprocessingResult with processed image
    """
    # Load image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Initialize preprocessor
    preprocessor = MammogramPreprocessor(target_size=target_size, **kwargs)
    
    # Process
    return preprocessor(image, laterality)


def create_circular_mask(
    shape: Tuple[int, int],
    center_x: int,
    center_y: int,
    radius: int,
    soft_edge: bool = True,
    edge_width: int = 5
) -> np.ndarray:
    """
    Create circular mask from MIAS (x, y, radius) annotation.
    
    Used for weak supervision loss - penalizing CAM energy
    outside the annotated region.
    
    Args:
        shape: (height, width) of output mask
        center_x, center_y: Circle center
        radius: Circle radius
        soft_edge: If True, create soft edge for smoother gradients
        edge_width: Width of soft edge transition
        
    Returns:
        Mask array with 1.0 inside circle, 0.0 outside
    """
    h, w = shape
    Y, X = np.ogrid[:h, :w]
    
    # Distance from center
    dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    
    if soft_edge:
        # Soft edge using sigmoid-like transition
        mask = 1.0 - np.clip((dist - radius) / edge_width, 0, 1)
    else:
        # Hard edge
        mask = (dist <= radius).astype(np.float32)
    
    return mask


def visualize_preprocessing(
    original: np.ndarray,
    result: PreprocessingResult,
    annotation: Optional[Tuple[int, int, int]] = None,
    save_path: Optional[Path] = None
):
    """
    Visualize preprocessing steps for debugging/validation.
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Original
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Preprocessed
    axes[1].imshow(result.image, cmap='gray')
    axes[1].set_title('Preprocessed')
    axes[1].axis('off')
    
    # Breast mask
    axes[2].imshow(result.breast_mask, cmap='gray')
    axes[2].set_title('Breast Mask')
    axes[2].axis('off')
    
    # With annotation
    axes[3].imshow(result.image, cmap='gray')
    if annotation is not None:
        x, y, r = annotation
        circle = plt.Circle((x, y), r, fill=False, color='red', linewidth=2)
        axes[3].add_patch(circle)
        axes[3].plot(x, y, 'r+', markersize=10)
    axes[3].set_title('With Annotation')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
