"""
Data Augmentation for Mammography
=================================

Carefully designed augmentations that preserve diagnostic features.
Mammography augmentation differs from natural images:
- Must preserve tissue patterns
- Cannot over-distort calcifications
- Intensity variations must be realistic
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict, Any
import albumentations as A
from albumentations.pytorch import ToTensorV2


class MammogramAugmentation:
    """
    Mammography-specific augmentation pipeline.
    
    Principles:
    - Geometric transforms: conservative (preserve lesion shapes)
    - Intensity transforms: simulate acquisition variations
    - No color augmentation (grayscale images)
    - No aggressive cropping (might remove lesions)
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (512, 512),
        is_training: bool = True,
        p_geometric: float = 0.5,
        p_intensity: float = 0.5,
    ):
        self.image_size = image_size
        self.is_training = is_training
        
        if is_training:
            self.transform = self._get_train_transform(p_geometric, p_intensity)
        else:
            self.transform = self._get_val_transform()
    
    def _get_train_transform(
        self, 
        p_geometric: float,
        p_intensity: float
    ) -> A.Compose:
        """Training augmentation pipeline"""
        return A.Compose([
            # Geometric transforms (conservative)
            A.OneOf([
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    p=1.0
                ),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                    rotate=(-10, 10),
                    shear=(-5, 5),
                    mode=cv2.BORDER_CONSTANT,
                    p=1.0
                ),
            ], p=p_geometric),
            
            # Elastic deformation (very subtle for mammograms)
            A.ElasticTransform(
                alpha=50,
                sigma=10,
                p=0.2
            ),
            
            # Intensity variations (simulate acquisition differences)
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.15,
                    contrast_limit=0.15,
                    p=1.0
                ),
                A.RandomGamma(
                    gamma_limit=(80, 120),
                    p=1.0
                ),
            ], p=p_intensity),
            
            # Simulate X-ray noise
            A.GaussNoise(
                var_limit=(5, 25),
                mean=0,
                p=0.3
            ),
            
            # Subtle blur (simulate motion/scatter)
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=3, p=1.0),
            ], p=0.2),
            
            # Ensure correct size
            A.Resize(self.image_size[0], self.image_size[1]),
            
            # To tensor
            ToTensorV2(),
        ])
    
    def _get_val_transform(self) -> A.Compose:
        """Validation/test transform (no augmentation)"""
        return A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            ToTensorV2(),
        ])
    
    def __call__(
        self, 
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        keypoints: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Apply augmentation.
        
        Args:
            image: Grayscale image (H, W) or (H, W, 1)
            mask: Optional mask for localization
            keypoints: Optional keypoints [(x, y, ...), ...]
            
        Returns:
            Dict with 'image', 'mask', 'keypoints' (if provided)
        """
        # Ensure correct shape
        if image.ndim == 2:
            image = image[:, :, np.newaxis]
        
        # Prepare transform arguments
        transform_kwargs = {'image': image}
        
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, :, np.newaxis]
            transform_kwargs['mask'] = mask
        
        # Apply transform
        result = self.transform(**transform_kwargs)
        
        return result


def get_train_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get training augmentation pipeline"""
    return MammogramAugmentation(
        image_size=image_size,
        is_training=True
    ).transform


def get_val_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get validation augmentation pipeline"""
    return MammogramAugmentation(
        image_size=image_size,
        is_training=False
    ).transform


class MixupCutmix:
    """
    Mixup and Cutmix augmentation for mammography.
    
    Applied at batch level during training.
    Useful for small datasets to create virtual samples.
    """
    
    def __init__(
        self,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        mixup_prob: float = 0.5,
        cutmix_prob: float = 0.5,
    ):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mixup_prob = mixup_prob
        self.cutmix_prob = cutmix_prob
    
    def __call__(self, images, labels):
        """
        Apply mixup or cutmix to batch.
        
        Args:
            images: Batch of images (B, C, H, W)
            labels: Batch of labels (B,) or (B, num_classes)
            
        Returns:
            Mixed images, labels_a, labels_b, lambda
        """
        import torch
        
        batch_size = images.size(0)
        
        # Decide which augmentation to use
        r = np.random.random()
        
        if r < self.mixup_prob:
            # Mixup
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            index = torch.randperm(batch_size).to(images.device)
            
            mixed_images = lam * images + (1 - lam) * images[index]
            labels_a, labels_b = labels, labels[index]
            
        elif r < self.mixup_prob + self.cutmix_prob:
            # Cutmix
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            index = torch.randperm(batch_size).to(images.device)
            
            bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)
            
            mixed_images = images.clone()
            mixed_images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
            
            # Adjust lambda by actual box area
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
            
            labels_a, labels_b = labels, labels[index]
        else:
            # No augmentation
            return images, labels, labels, 1.0
        
        return mixed_images, labels_a, labels_b, lam
    
    def _rand_bbox(self, size, lam):
        """Generate random bounding box for cutmix"""
        W = size[-1]
        H = size[-2]
        
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        # Uniform sampling
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2


class TestTimeAugmentation:
    """
    Test-time augmentation for mammography.
    
    Apply multiple augmentations at inference and aggregate predictions.
    Improves robustness, especially for edge cases.
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int] = (512, 512),
        n_augmentations: int = 5,
    ):
        self.image_size = image_size
        self.n_augmentations = n_augmentations
        
        # Define TTA transforms
        self.transforms = [
            # Original
            A.Compose([
                A.Resize(image_size[0], image_size[1]),
                ToTensorV2(),
            ]),
            # Horizontal flip
            A.Compose([
                A.HorizontalFlip(p=1.0),
                A.Resize(image_size[0], image_size[1]),
                ToTensorV2(),
            ]),
            # Slight rotation
            A.Compose([
                A.Rotate(limit=5, p=1.0, border_mode=cv2.BORDER_CONSTANT),
                A.Resize(image_size[0], image_size[1]),
                ToTensorV2(),
            ]),
            # Brightness variation
            A.Compose([
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
                A.Resize(image_size[0], image_size[1]),
                ToTensorV2(),
            ]),
            # Scale variation
            A.Compose([
                A.RandomScale(scale_limit=0.1, p=1.0),
                A.Resize(image_size[0], image_size[1]),
                ToTensorV2(),
            ]),
        ]
    
    def __call__(self, image: np.ndarray):
        """
        Generate TTA variants of an image.
        
        Args:
            image: Input image (H, W) or (H, W, 1)
            
        Returns:
            List of augmented image tensors
        """
        if image.ndim == 2:
            image = image[:, :, np.newaxis]
        
        augmented = []
        for transform in self.transforms[:self.n_augmentations]:
            result = transform(image=image)
            augmented.append(result['image'])
        
        return augmented
