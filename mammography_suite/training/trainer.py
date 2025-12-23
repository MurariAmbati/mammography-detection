"""
Trainer
=======

Main training loop for MIAS Mammography Detection Suite.

Implements:
- Multi-task training with dynamic loss weighting
- Cosine annealing with warmup
- Early stopping on validation AUC
- Checkpoint management
- Metric logging
"""

import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..losses.multi_task_loss import MultiTaskLoss
from ..evaluation.metrics import MammographyMetrics
from ..evaluation.calibration import CalibrationEvaluator
from .scheduler import get_scheduler
from .utils import (
    AverageMeter,
    MetricTracker,
    get_gradient_norm,
    clip_gradients,
    save_checkpoint,
)


@dataclass
class TrainingState:
    """State of training"""
    epoch: int = 0
    global_step: int = 0
    best_metric: float = 0.0
    best_epoch: int = 0
    early_stop_counter: int = 0
    is_finished: bool = False
    history: Dict[str, List[float]] = field(default_factory=dict)


class TrainingCallback(ABC):
    """Base class for training callbacks"""
    
    @abstractmethod
    def on_epoch_end(
        self,
        state: TrainingState,
        metrics: Dict[str, float],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ):
        pass
    
    def on_train_begin(self, model: nn.Module):
        pass
    
    def on_train_end(self, state: TrainingState):
        pass


class EarlyStoppingCallback(TrainingCallback):
    """Early stopping based on validation metric"""
    
    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.001,
        metric_name: str = 'val_auc',
        mode: str = 'max',
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.mode = mode
    
    def on_epoch_end(
        self,
        state: TrainingState,
        metrics: Dict[str, float],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ):
        current = metrics.get(self.metric_name, 0)
        
        if self.mode == 'max':
            improved = current > state.best_metric + self.min_delta
        else:
            improved = current < state.best_metric - self.min_delta
        
        if improved:
            state.best_metric = current
            state.best_epoch = state.epoch
            state.early_stop_counter = 0
        else:
            state.early_stop_counter += 1
        
        if state.early_stop_counter >= self.patience:
            print(f"\nEarly stopping at epoch {state.epoch}")
            print(f"Best {self.metric_name}: {state.best_metric:.4f} at epoch {state.best_epoch}")
            state.is_finished = True


class CheckpointCallback(TrainingCallback):
    """Save model checkpoints"""
    
    def __init__(
        self,
        save_dir: Path,
        metric_name: str = 'val_auc',
        mode: str = 'max',
        save_best_only: bool = False,
        save_freq: int = 1,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metric_name = metric_name
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.best_value = float('-inf') if mode == 'max' else float('inf')
    
    def on_epoch_end(
        self,
        state: TrainingState,
        metrics: Dict[str, float],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ):
        current = metrics.get(self.metric_name, 0)
        
        if self.mode == 'max':
            is_best = current > self.best_value
        else:
            is_best = current < self.best_value
        
        if is_best:
            self.best_value = current
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                epoch=state.epoch,
                metrics=metrics,
                path=str(self.save_dir / 'best_model.pt'),
            )
        
        if not self.save_best_only and state.epoch % self.save_freq == 0:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                epoch=state.epoch,
                metrics=metrics,
                path=str(self.save_dir / f'checkpoint_epoch_{state.epoch}.pt'),
            )


class LoggingCallback(TrainingCallback):
    """Log training progress"""
    
    def __init__(self, log_dir: Optional[Path] = None, use_wandb: bool = False):
        self.log_dir = Path(log_dir) if log_dir else None
        self.use_wandb = use_wandb
        
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def on_epoch_end(
        self,
        state: TrainingState,
        metrics: Dict[str, float],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ):
        # Print metrics
        print(f"\nEpoch {state.epoch} Summary:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # Log to wandb if available
        if self.use_wandb:
            try:
                import wandb
                wandb.log(metrics, step=state.epoch)
            except ImportError:
                pass
        
        # Save to file
        if self.log_dir:
            import json
            log_path = self.log_dir / 'training_log.jsonl'
            with open(log_path, 'a') as f:
                log_entry = {'epoch': state.epoch, **metrics}
                f.write(json.dumps(log_entry) + '\n')


class Trainer:
    """
    Main trainer for mammography detection.
    
    Handles:
    - Multi-task training with coupled losses
    - Validation with comprehensive metrics
    - Learning rate scheduling
    - Checkpointing and early stopping
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: MultiTaskLoss,
        optimizer: torch.optim.Optimizer,
        scheduler_name: str = 'cosine',
        total_epochs: int = 100,
        warmup_epochs: int = 5,
        device: str = 'cuda',
        gradient_clip: float = 1.0,
        callbacks: Optional[List[TrainingCallback]] = None,
        mixed_precision: bool = True,
    ):
        """
        Initialize trainer.
        
        Args:
            model: MammographyNet model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Multi-task loss function
            optimizer: Optimizer
            scheduler_name: LR scheduler name
            total_epochs: Total training epochs
            warmup_epochs: Warmup epochs
            device: Training device
            gradient_clip: Max gradient norm
            callbacks: List of callbacks
            mixed_precision: Use automatic mixed precision
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.gradient_clip = gradient_clip
        self.callbacks = callbacks or []
        self.mixed_precision = mixed_precision
        
        # Learning rate scheduler
        self.scheduler = get_scheduler(
            name=scheduler_name,
            optimizer=optimizer,
            total_epochs=total_epochs,
            warmup_epochs=warmup_epochs,
        )
        
        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler('cuda') if mixed_precision else None
        
        # Metrics
        self.metrics_calculator = MammographyMetrics()
        self.calibration_evaluator = CalibrationEvaluator()
        
        # State
        self.state = TrainingState()
        self.total_epochs = total_epochs
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        # Metric trackers
        loss_tracker = MetricTracker(
            'total', 'malignancy', 'abnormality', 'cam', 'uncertainty'
        )
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.state.epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            images = batch['image'].to(self.device)
            targets = {
                'malignancy': batch['malignancy'].to(self.device),
                'abnormality': batch['abnormality'].to(self.device),
            }
            
            # Optional targets
            if 'mask' in batch:
                targets['mask'] = batch['mask'].to(self.device)
            if 'density' in batch:
                targets['density'] = batch['density'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.mixed_precision:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss, loss_dict = self.criterion(outputs, targets)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                clip_gradients(self.model, self.gradient_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss, loss_dict = self.criterion(outputs, targets)
                
                loss.backward()
                clip_gradients(self.model, self.gradient_clip)
                self.optimizer.step()
            
            # Update trackers
            batch_size = images.size(0)
            loss_tracker.update('total', loss.item(), batch_size)
            for key, value in loss_dict.items():
                if key in loss_tracker.metrics:
                    loss_tracker.update(key, value, batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_tracker.metrics["total"].avg:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}',
            })
            
            self.state.global_step += 1
        
        return {f'train_{k}': v for k, v in loss_tracker.result().items()}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        # Collect predictions
        all_preds = []
        all_targets = []
        all_abnorm_preds = []
        all_abnorm_targets = []
        
        loss_tracker = MetricTracker('total')
        
        for batch in tqdm(self.val_loader, desc='Validation'):
            images = batch['image'].to(self.device)
            targets = {
                'malignancy': batch['malignancy'].to(self.device),
                'abnormality': batch['abnormality'].to(self.device),
            }
            
            if 'mask' in batch:
                targets['mask'] = batch['mask'].to(self.device)
            if 'density' in batch:
                targets['density'] = batch['density'].to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss, _ = self.criterion(outputs, targets)
            
            loss_tracker.update('total', loss.item(), images.size(0))
            
            # Collect predictions
            all_preds.append(outputs.malignancy_prob.cpu())
            all_targets.append(targets['malignancy'].cpu())
            all_abnorm_preds.append(outputs.abnormality_prob.cpu())
            all_abnorm_targets.append(targets['abnormality'].cpu())
        
        # Concatenate
        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()
        abnorm_preds = torch.cat(all_abnorm_preds).numpy()
        abnorm_targets = torch.cat(all_abnorm_targets).numpy()
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_all(
            y_true=targets,
            y_pred=preds,
            abnorm_true=abnorm_targets,
            abnorm_pred=abnorm_preds,
        )
        
        # Add loss
        metrics['val_loss'] = loss_tracker.metrics['total'].avg
        
        # Add calibration metrics
        ece = self.calibration_evaluator.compute_ece(preds, targets)
        metrics['val_ece'] = ece
        
        return metrics
    
    def fit(self) -> TrainingState:
        """
        Run full training.
        
        Returns:
            Final training state
        """
        # Notify callbacks of training start
        for callback in self.callbacks:
            callback.on_train_begin(self.model)
        
        print(f"Starting training for {self.total_epochs} epochs")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(self.total_epochs):
            self.state.epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Combine metrics
            metrics = {**train_metrics, **val_metrics}
            metrics['lr'] = self.optimizer.param_groups[0]['lr']
            metrics['epoch_time'] = time.time() - epoch_start
            
            # Store history
            for key, value in metrics.items():
                if key not in self.state.history:
                    self.state.history[key] = []
                self.state.history[key].append(value)
            
            # Update scheduler
            self.scheduler.step()
            
            # Run callbacks
            for callback in self.callbacks:
                callback.on_epoch_end(
                    state=self.state,
                    metrics=metrics,
                    model=self.model,
                    optimizer=self.optimizer,
                )
            
            # Check for early stopping
            if self.state.is_finished:
                break
        
        # Notify callbacks of training end
        for callback in self.callbacks:
            callback.on_train_end(self.state)
        
        return self.state


def create_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config,
    checkpoint_dir: Path,
    log_dir: Optional[Path] = None,
) -> Trainer:
    """
    Factory function to create trainer with standard configuration.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        checkpoint_dir: Directory for checkpoints
        log_dir: Optional logging directory
        
    Returns:
        Configured Trainer instance
    """
    from .utils import get_optimizer
    
    # Create optimizer
    optimizer = get_optimizer(
        model=model,
        name='adamw',
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        different_lr_backbone=True,
        backbone_lr_factor=0.1,
    )
    
    # Create loss
    criterion = MultiTaskLoss(
        malignancy_weight=config.loss_weights.get('malignancy', 1.0),
        abnormality_weight=config.loss_weights.get('abnormality', 0.5),
        cam_weight=config.loss_weights.get('cam', 0.3),
        uncertainty_weight=config.loss_weights.get('uncertainty', 0.2),
        learnable_weights=config.learnable_loss_weights,
    )
    
    # Create callbacks
    callbacks = [
        EarlyStoppingCallback(
            patience=config.early_stopping_patience,
            metric_name='val_auc',
            mode='max',
        ),
        CheckpointCallback(
            save_dir=checkpoint_dir,
            metric_name='val_auc',
            mode='max',
            save_best_only=True,
        ),
        LoggingCallback(log_dir=log_dir),
    ]
    
    return Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler_name='cosine',
        total_epochs=config.epochs,
        warmup_epochs=config.warmup_epochs,
        device=config.device,
        gradient_clip=config.gradient_clip,
        callbacks=callbacks,
        mixed_precision=config.mixed_precision,
    )
