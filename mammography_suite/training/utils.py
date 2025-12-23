"""
Training Utilities
==================

Helper functions for training.
"""

import random
import os
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        trainable_only: Only count trainable parameters
        
    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_optimizer(
    model: nn.Module,
    name: str = 'adamw',
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    betas: tuple = (0.9, 0.999),
    different_lr_backbone: bool = True,
    backbone_lr_factor: float = 0.1,
    **kwargs,
) -> torch.optim.Optimizer:
    """
    Create optimizer with optional different learning rates.
    
    From MIAS specification:
    - AdamW with weight decay 1e-4
    - Lower learning rate for pretrained backbone
    
    Args:
        model: Model to optimize
        name: Optimizer name ('adamw', 'adam', 'sgd')
        lr: Base learning rate
        weight_decay: Weight decay
        betas: Adam betas
        different_lr_backbone: Use different lr for backbone
        backbone_lr_factor: Factor for backbone lr
        **kwargs: Additional optimizer arguments
        
    Returns:
        Optimizer
    """
    if different_lr_backbone and hasattr(model, 'backbone'):
        # Separate parameter groups
        backbone_params = list(model.backbone.parameters())
        backbone_param_ids = set(id(p) for p in backbone_params)
        
        other_params = [p for p in model.parameters() 
                       if id(p) not in backbone_param_ids and p.requires_grad]
        
        param_groups = [
            {'params': backbone_params, 'lr': lr * backbone_lr_factor},
            {'params': other_params, 'lr': lr},
        ]
    else:
        param_groups = [{'params': model.parameters(), 'lr': lr}]
    
    name = name.lower()
    
    if name == 'adamw':
        return torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
        )
    
    elif name == 'adam':
        return torch.optim.Adam(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
        )
    
    elif name == 'sgd':
        return torch.optim.SGD(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0.9),
            nesterov=kwargs.get('nesterov', True),
        )
    
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def get_gradient_norm(model: nn.Module) -> float:
    """
    Compute gradient norm for monitoring.
    
    Args:
        model: Model with gradients
        
    Returns:
        Total gradient norm
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def clip_gradients(
    model: nn.Module,
    max_norm: float = 1.0,
) -> float:
    """
    Clip gradients by norm.
    
    Args:
        model: Model with gradients
        max_norm: Maximum gradient norm
        
    Returns:
        Original gradient norm
    """
    return torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm,
    )


def freeze_backbone(model: nn.Module, freeze: bool = True):
    """
    Freeze or unfreeze backbone parameters.
    
    Args:
        model: Model with backbone
        freeze: Whether to freeze
    """
    if hasattr(model, 'backbone'):
        for param in model.backbone.parameters():
            param.requires_grad = not freeze


def unfreeze_backbone_gradually(
    model: nn.Module,
    epoch: int,
    unfreeze_schedule: Dict[int, List[str]],
):
    """
    Gradually unfreeze backbone layers.
    
    Args:
        model: Model with backbone
        epoch: Current epoch
        unfreeze_schedule: Dict mapping epoch -> list of layer names to unfreeze
    """
    if epoch in unfreeze_schedule:
        layers_to_unfreeze = unfreeze_schedule[epoch]
        for name, param in model.backbone.named_parameters():
            for layer_name in layers_to_unfreeze:
                if layer_name in name:
                    param.requires_grad = True


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self, name: str = '', fmt: str = ':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class MetricTracker:
    """Track multiple metrics during training"""
    
    def __init__(self, *keys):
        self.keys = keys
        self.metrics = {key: AverageMeter(key) for key in keys}
        self.history = {key: [] for key in keys}
    
    def reset(self):
        for meter in self.metrics.values():
            meter.reset()
    
    def update(self, key: str, value: float, n: int = 1):
        if key in self.metrics:
            self.metrics[key].update(value, n)
    
    def result(self) -> Dict[str, float]:
        return {key: meter.avg for key, meter in self.metrics.items()}
    
    def save_epoch(self):
        for key, meter in self.metrics.items():
            self.history[key].append(meter.avg)
    
    def get_history(self, key: str) -> List[float]:
        return self.history.get(key, [])


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    path: str,
    config: Optional[Any] = None,
):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state
        epoch: Current epoch
        metrics: Current metrics
        path: Save path
        config: Optional config to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'config': config,
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler = None,
    device: str = 'cuda',
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        path: Checkpoint path
        model: Model to load into
        optimizer: Optional optimizer to load
        scheduler: Optional scheduler to load
        device: Device to load to
        
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint
