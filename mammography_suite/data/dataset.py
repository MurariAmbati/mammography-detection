"""
PyTorch Dataset Classes for MIAS
================================

Implements:
1. MIASDataset - Single mammogram dataset
2. BreastPairDataset - Paired left/right breast dataset for asymmetry
"""

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

from .label_parser import MIASMetadataParser, MIASRecord
from .preprocessing import MammogramPreprocessor, create_circular_mask
from .augmentation import get_train_transforms, get_val_transforms


class MIASDataset(Dataset):
    """
    PyTorch Dataset for MIAS mammography images.
    
    Returns:
    - image: Preprocessed mammogram tensor
    - labels: Dict with malignancy, abnormality, density, etc.
    - localization: Circular mask for weak supervision (if available)
    """
    
    def __init__(
        self,
        records: List[MIASRecord],
        image_size: Tuple[int, int] = (512, 512),
        transform=None,
        preprocessor: Optional[MammogramPreprocessor] = None,
        return_localization: bool = True,
    ):
        self.records = records
        self.image_size = image_size
        self.transform = transform
        self.return_localization = return_localization
        
        # Initialize preprocessor
        self.preprocessor = preprocessor or MammogramPreprocessor(
            target_size=image_size
        )
        
        # Filter records with valid image paths
        self.valid_records = [r for r in records if r.image_path and r.image_path.exists()]
        
        if len(self.valid_records) < len(records):
            print(f"Warning: {len(records) - len(self.valid_records)} images not found")
    
    def __len__(self) -> int:
        return len(self.valid_records)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        record = self.valid_records[idx]
        
        # Load image
        image = cv2.imread(str(record.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {record.image_path}")
        
        original_shape = image.shape
        
        # Preprocess
        result = self.preprocessor(image, record.laterality)
        image = result.image
        
        # Create localization mask if available
        loc_mask = None
        transformed_coords = None
        
        if self.return_localization and record.has_lesion:
            # Transform coordinates to preprocessed space
            x, y, r = self.preprocessor.transform_coordinates(
                record.center_x,
                record.center_y,
                record.radius,
                result,
                original_shape
            )
            transformed_coords = (x, y, r)
            
            # Create circular mask
            loc_mask = create_circular_mask(
                self.image_size,
                x, y, r,
                soft_edge=True
            )
        
        # Apply augmentation
        if self.transform is not None:
            # Ensure image is 3D for albumentations
            if image.ndim == 2:
                image = image[:, :, np.newaxis]
            
            if loc_mask is not None:
                transformed = self.transform(image=image, mask=loc_mask)
                image = transformed['image']
                loc_mask = transformed['mask']
            else:
                transformed = self.transform(image=image)
                image = transformed['image']
        else:
            # Convert to tensor manually
            if image.ndim == 2:
                image = image[np.newaxis, :, :]
            elif image.ndim == 3:
                image = np.transpose(image, (2, 0, 1))
            image = torch.from_numpy(image).float()
        
        # Ensure image has channel dimension
        if image.ndim == 2:
            image = image.unsqueeze(0)
        elif image.shape[0] != 1:
            image = image.mean(dim=0, keepdim=True)
        
        # Prepare labels
        labels = {
            'malignancy': torch.tensor(record.is_malignant, dtype=torch.float32),
            'abnormality': torch.tensor(
                record.abnormality_idx if record.abnormality_idx >= 0 else 0,
                dtype=torch.long
            ),
            'has_abnormality': torch.tensor(
                1 if record.abnormality_idx >= 0 else 0,
                dtype=torch.float32
            ),
            'density': torch.tensor(record.density_idx, dtype=torch.long),
            'has_lesion': torch.tensor(int(record.has_lesion), dtype=torch.float32),
        }
        
        # Localization target
        if loc_mask is not None:
            if isinstance(loc_mask, np.ndarray):
                loc_mask = torch.from_numpy(loc_mask).float()
            labels['loc_mask'] = loc_mask
            labels['loc_coords'] = torch.tensor(transformed_coords, dtype=torch.float32)
        else:
            # Empty mask for samples without localization
            labels['loc_mask'] = torch.zeros(self.image_size, dtype=torch.float32)
            labels['loc_coords'] = torch.tensor([0, 0, 0], dtype=torch.float32)
        
        # Metadata
        metadata = {
            'image_id': record.image_id,
            'patient_id': record.patient_id,
            'laterality': record.laterality,
        }
        
        return {
            'image': image,
            'labels': labels,
            'metadata': metadata,
        }


class BreastPairDataset(Dataset):
    """
    Dataset returning paired left/right breasts for asymmetry analysis.
    
    This is key for detecting architectural distortion and masses
    that present asymmetrically between breasts.
    """
    
    def __init__(
        self,
        parser: MIASMetadataParser,
        patient_ids: List[str],
        image_size: Tuple[int, int] = (512, 512),
        transform=None,
        preprocessor: Optional[MammogramPreprocessor] = None,
    ):
        self.parser = parser
        self.patient_ids = patient_ids
        self.image_size = image_size
        self.transform = transform
        
        self.preprocessor = preprocessor or MammogramPreprocessor(
            target_size=image_size
        )
        
        # Filter patients with both breasts available
        self.valid_patients = []
        for pid in patient_ids:
            left, right = parser.get_paired_breasts(pid)
            if (left and left.image_path and left.image_path.exists() and
                right and right.image_path and right.image_path.exists()):
                self.valid_patients.append(pid)
        
        print(f"BreastPairDataset: {len(self.valid_patients)} patients with paired images")
    
    def __len__(self) -> int:
        return len(self.valid_patients)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        patient_id = self.valid_patients[idx]
        left_record, right_record = self.parser.get_paired_breasts(patient_id)
        
        # Load and preprocess both breasts
        left_data = self._process_breast(left_record)
        right_data = self._process_breast(right_record)
        
        # Patient-level malignancy (either breast malignant)
        patient_malignant = left_record.is_malignant or right_record.is_malignant
        
        # Combined labels
        labels = {
            'patient_malignancy': torch.tensor(int(patient_malignant), dtype=torch.float32),
            'left_malignancy': torch.tensor(left_record.is_malignant, dtype=torch.float32),
            'right_malignancy': torch.tensor(right_record.is_malignant, dtype=torch.float32),
            'left_abnormality': torch.tensor(
                left_record.abnormality_idx if left_record.abnormality_idx >= 0 else 0,
                dtype=torch.long
            ),
            'right_abnormality': torch.tensor(
                right_record.abnormality_idx if right_record.abnormality_idx >= 0 else 0,
                dtype=torch.long
            ),
            'left_density': torch.tensor(left_record.density_idx, dtype=torch.long),
            'right_density': torch.tensor(right_record.density_idx, dtype=torch.long),
            'left_has_lesion': torch.tensor(int(left_record.has_lesion), dtype=torch.float32),
            'right_has_lesion': torch.tensor(int(right_record.has_lesion), dtype=torch.float32),
            'left_loc_mask': left_data['loc_mask'],
            'right_loc_mask': right_data['loc_mask'],
        }
        
        metadata = {
            'patient_id': patient_id,
            'left_image_id': left_record.image_id,
            'right_image_id': right_record.image_id,
        }
        
        return {
            'left_image': left_data['image'],
            'right_image': right_data['image'],
            'labels': labels,
            'metadata': metadata,
        }
    
    def _process_breast(self, record: MIASRecord) -> Dict[str, torch.Tensor]:
        """Process single breast image"""
        # Load image
        image = cv2.imread(str(record.image_path), cv2.IMREAD_GRAYSCALE)
        original_shape = image.shape
        
        # Preprocess (orientation normalized - all become left-facing)
        result = self.preprocessor(image, record.laterality)
        image = result.image
        
        # Create localization mask if available
        loc_mask = torch.zeros(self.image_size, dtype=torch.float32)
        
        if record.has_lesion:
            x, y, r = self.preprocessor.transform_coordinates(
                record.center_x,
                record.center_y,
                record.radius,
                result,
                original_shape
            )
            loc_mask = torch.from_numpy(
                create_circular_mask(self.image_size, x, y, r, soft_edge=True)
            ).float()
        
        # Apply transform
        if self.transform is not None:
            if image.ndim == 2:
                image = image[:, :, np.newaxis]
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            if image.ndim == 2:
                image = image[np.newaxis, :, :]
            image = torch.from_numpy(image).float()
        
        # Ensure channel dimension
        if image.ndim == 2:
            image = image.unsqueeze(0)
        
        return {
            'image': image,
            'loc_mask': loc_mask,
        }


def create_data_loaders(
    data_root: Path,
    batch_size: int = 8,
    image_size: Tuple[int, int] = (512, 512),
    num_workers: int = 4,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    random_seed: int = 42,
    use_pairs: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, MIASMetadataParser]:
    """
    Create train/val/test data loaders with patient-level splits.
    
    Args:
        data_root: Path to MIAS data directory
        batch_size: Batch size
        image_size: Target image size
        num_workers: DataLoader workers
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        random_seed: Random seed for reproducibility
        use_pairs: If True, return BreastPairDataset loaders
        
    Returns:
        train_loader, val_loader, test_loader, parser
    """
    # Parse metadata
    parser = MIASMetadataParser(data_root)
    parser.parse()
    
    print(f"Dataset Statistics:")
    stats = parser.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Patient-level split
    train_ids, val_ids, test_ids = parser.patient_level_split(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=1 - train_ratio - val_ratio,
        random_seed=random_seed
    )
    
    print(f"\nSplit: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test patients")
    
    # Get transforms
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)
    
    # Create preprocessor
    preprocessor = MammogramPreprocessor(target_size=image_size)
    
    if use_pairs:
        # Paired breast datasets
        train_dataset = BreastPairDataset(
            parser, train_ids, image_size, train_transform, preprocessor
        )
        val_dataset = BreastPairDataset(
            parser, val_ids, image_size, val_transform, preprocessor
        )
        test_dataset = BreastPairDataset(
            parser, test_ids, image_size, val_transform, preprocessor
        )
    else:
        # Single mammogram datasets
        def get_records_for_patients(patient_ids):
            records = []
            for pid in patient_ids:
                records.extend(parser.patient_to_records.get(pid, []))
            return records
        
        train_records = get_records_for_patients(train_ids)
        val_records = get_records_for_patients(val_ids)
        test_records = get_records_for_patients(test_ids)
        
        train_dataset = MIASDataset(
            train_records, image_size, train_transform, preprocessor
        )
        val_dataset = MIASDataset(
            val_records, image_size, val_transform, preprocessor
        )
        test_dataset = MIASDataset(
            test_records, image_size, val_transform, preprocessor
        )
    
    print(f"Datasets: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test samples")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader, parser


class BalancedSampler(torch.utils.data.Sampler):
    """
    Balanced sampler for handling class imbalance in MIAS.
    
    Oversamples minority class (typically malignant) to balance
    training batches.
    """
    
    def __init__(self, dataset: MIASDataset, oversample_ratio: float = 2.0):
        self.dataset = dataset
        self.oversample_ratio = oversample_ratio
        
        # Get malignancy labels
        self.labels = [
            record.is_malignant for record in dataset.valid_records
        ]
        
        # Count classes
        n_positive = sum(self.labels)
        n_negative = len(self.labels) - n_positive
        
        # Calculate weights
        weight_positive = 1.0 / max(n_positive, 1)
        weight_negative = 1.0 / max(n_negative, 1)
        
        self.weights = torch.tensor([
            weight_positive if label else weight_negative
            for label in self.labels
        ])
        
        # Number of samples
        self.num_samples = int(len(self.labels) * oversample_ratio)
    
    def __iter__(self):
        indices = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=True
        )
        return iter(indices.tolist())
    
    def __len__(self):
        return self.num_samples
