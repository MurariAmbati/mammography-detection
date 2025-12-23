"""
Learning Rate Schedulers
========================

Custom schedulers with warmup support.
"""

import math
from typing import Optional

import torch
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR, ReduceLROnPlateau


class WarmupScheduler(_LRScheduler):
    """
    Linear warmup scheduler.
    
    Linearly increases learning rate from 0 to base_lr over warmup_steps.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch >= self.warmup_steps:
            return [group['lr'] for group in self.optimizer.param_groups]
        
        warmup_factor = (self.last_epoch + 1) / self.warmup_steps
        return [base_lr * warmup_factor for base_lr in self.base_lrs]


class CosineWarmupScheduler(_LRScheduler):
    """
    Cosine annealing with linear warmup.
    
    From MIAS specification:
    - Linear warmup for first `warmup_epochs` epochs
    - Cosine decay from base_lr to min_lr
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-7,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            warmup_factor = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (
                self.total_epochs - self.warmup_epochs
            )
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_factor
                for base_lr in self.base_lrs
            ]


class PolynomialWarmupScheduler(_LRScheduler):
    """
    Polynomial decay with warmup.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        power: float = 1.0,
        min_lr: float = 1e-7,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.power = power
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            warmup_factor = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / (
                self.total_epochs - self.warmup_epochs
            )
            decay_factor = (1 - progress) ** self.power
            return [
                self.min_lr + (base_lr - self.min_lr) * decay_factor
                for base_lr in self.base_lrs
            ]


class OneCycleLR(_LRScheduler):
    """
    One Cycle Learning Rate policy.
    
    Ramps up to max_lr, then anneals to min_lr.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        total_steps: int,
        pct_start: float = 0.3,
        anneal_strategy: str = 'cos',
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        last_epoch: int = -1,
    ):
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.anneal_strategy = anneal_strategy
        self.div_factor = div_factor
        self.final_div_factor = final_div_factor
        
        self.initial_lr = max_lr / div_factor
        self.final_lr = max_lr / final_div_factor
        self.step_up = int(total_steps * pct_start)
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.step_up:
            # Ramp up
            progress = self.last_epoch / self.step_up
            if self.anneal_strategy == 'cos':
                factor = 0.5 * (1 + math.cos(math.pi * (1 - progress)))
            else:
                factor = progress
            lr = self.initial_lr + (self.max_lr - self.initial_lr) * factor
        else:
            # Anneal down
            progress = (self.last_epoch - self.step_up) / (self.total_steps - self.step_up)
            if self.anneal_strategy == 'cos':
                factor = 0.5 * (1 + math.cos(math.pi * progress))
            else:
                factor = 1 - progress
            lr = self.final_lr + (self.max_lr - self.final_lr) * factor
        
        return [lr for _ in self.base_lrs]


def get_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 5,
    min_lr: float = 1e-7,
    **kwargs,
) -> _LRScheduler:
    """
    Factory function for learning rate schedulers.
    
    Args:
        name: Scheduler name ('cosine', 'cosine_warmup', 'polynomial', 'reduce', 'onecycle')
        optimizer: Optimizer to schedule
        total_epochs: Total training epochs
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate
        **kwargs: Additional scheduler arguments
        
    Returns:
        Learning rate scheduler
    """
    name = name.lower()
    
    if name in ['cosine', 'cosine_warmup']:
        return CosineWarmupScheduler(
            optimizer=optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=total_epochs,
            min_lr=min_lr,
        )
    
    elif name == 'polynomial':
        return PolynomialWarmupScheduler(
            optimizer=optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=total_epochs,
            power=kwargs.get('power', 1.0),
            min_lr=min_lr,
        )
    
    elif name == 'reduce':
        return ReduceLROnPlateau(
            optimizer=optimizer,
            mode='max',
            factor=kwargs.get('factor', 0.1),
            patience=kwargs.get('patience', 10),
            min_lr=min_lr,
        )
    
    elif name == 'onecycle':
        return OneCycleLR(
            optimizer=optimizer,
            max_lr=kwargs.get('max_lr', optimizer.param_groups[0]['lr']),
            total_steps=total_epochs,
            pct_start=warmup_epochs / total_epochs,
        )
    
    else:
        raise ValueError(f"Unknown scheduler: {name}")
