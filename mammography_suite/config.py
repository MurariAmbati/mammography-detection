"""
Configuration settings for MIAS Mammography Detection Suite
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from pathlib import Path


@dataclass
class DataConfig:
    """Data-related configuration"""
    # Paths
    data_root: Path = Path("./data/mias")
    metadata_file: str = "Info.txt"
    
    # Image settings
    image_size: Tuple[int, int] = (512, 512)
    original_size: Tuple[int, int] = (1024, 1024)
    
    # Normalization
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: Tuple[int, int] = (8, 8)
    use_log_transform: bool = True
    
    # Split ratios (patient-level)
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Augmentation
    augment_train: bool = True
    random_seed: int = 42


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Backbone
    backbone: str = "resnet18"  # Options: resnet18, resnet34, convnext_tiny
    pretrained: bool = True
    freeze_layers: int = 4  # Number of initial layers to freeze
    
    # Feature dimensions
    feature_dim: int = 512
    hidden_dim: int = 256
    
    # Heads configuration
    num_abnormality_classes: int = 6  # CALC, CIRC, SPIC, MISC, ARCH, ASYM
    num_density_classes: int = 3  # FAT, GLA, DEN
    
    # CAM settings
    cam_resolution: Tuple[int, int] = (16, 16)
    
    # Dropout for uncertainty
    dropout_rate: float = 0.3
    
    # Asymmetry module
    use_asymmetry: bool = True
    asymmetry_hidden_dim: int = 128


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Basic training
    batch_size: int = 8
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    
    # Scheduler
    scheduler: str = "cosine"  # Options: cosine, step, plateau
    warmup_epochs: int = 5
    
    # Loss weights (multi-task)
    malignancy_weight: float = 1.0
    abnormality_weight: float = 0.5
    cam_alignment_weight: float = 0.3
    asymmetry_weight: float = 0.2
    
    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4
    
    # Checkpointing
    save_best_only: bool = True
    checkpoint_dir: Path = Path("./checkpoints")
    
    # Device
    device: str = "cuda"  # Options: cuda, mps, cpu
    num_workers: int = 4


@dataclass
class UncertaintyConfig:
    """Uncertainty estimation configuration"""
    # Monte Carlo Dropout
    mc_samples: int = 30
    
    # Triage thresholds
    risk_low_threshold: float = 0.3
    risk_high_threshold: float = 0.7
    uncertainty_threshold: float = 0.15
    
    # Calibration
    num_calibration_bins: int = 15
    temperature_scaling: bool = True


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    # Metrics
    specificity_at_sensitivity: float = 0.90
    
    # Visualization
    save_heatmaps: bool = True
    save_calibration_curves: bool = True
    save_failure_cases: bool = True
    num_failure_cases: int = 20
    
    # Output
    output_dir: Path = Path("./outputs")


@dataclass
class MIASConfig:
    """Master configuration combining all sub-configs"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def __post_init__(self):
        """Create necessary directories"""
        self.training.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation.output_dir.mkdir(parents=True, exist_ok=True)


# Abnormality type mapping
ABNORMALITY_TYPES = {
    'CALC': 0,  # Calcification
    'CIRC': 1,  # Well-defined/circumscribed masses
    'SPIC': 2,  # Spiculated masses
    'MISC': 3,  # Other, ill-defined masses
    'ARCH': 4,  # Architectural distortion
    'ASYM': 5,  # Asymmetry
    'NORM': -1  # Normal (no abnormality)
}

# Severity mapping
SEVERITY_TYPES = {
    'B': 0,  # Benign
    'M': 1,  # Malignant
    'N': -1  # Normal
}

# Tissue density mapping
DENSITY_TYPES = {
    'F': 0,  # Fatty
    'G': 1,  # Fatty-glandular
    'D': 2   # Dense-glandular
}

# Triage categories
TRIAGE_CATEGORIES = {
    'CLEAR': 0,
    'REVIEW': 1,
    'URGENT': 2
}


def get_default_config() -> MIASConfig:
    """Get default configuration"""
    return MIASConfig()


def get_config_for_device() -> MIASConfig:
    """Get configuration optimized for available device"""
    import torch
    
    config = MIASConfig()
    
    if torch.cuda.is_available():
        config.training.device = "cuda"
        config.training.batch_size = 16
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        config.training.device = "mps"
        config.training.batch_size = 8
    else:
        config.training.device = "cpu"
        config.training.batch_size = 4
        config.training.num_workers = 0
    
    return config
