"""
Training module for MIAS Mammography Detection Suite
"""

from .trainer import (
    Trainer,
    TrainingState,
    TrainingCallback,
    EarlyStoppingCallback,
    CheckpointCallback,
    LoggingCallback,
    create_trainer,
)

from .scheduler import (
    get_scheduler,
    CosineWarmupScheduler,
    WarmupScheduler,
)

from .utils import (
    seed_everything,
    count_parameters,
    get_optimizer,
)

__all__ = [
    # Trainer
    'Trainer',
    'TrainingState',
    'TrainingCallback',
    'EarlyStoppingCallback',
    'CheckpointCallback',
    'LoggingCallback',
    'create_trainer',
    # Scheduler
    'get_scheduler',
    'CosineWarmupScheduler',
    'WarmupScheduler',
    # Utils
    'seed_everything',
    'count_parameters',
    'get_optimizer',
]
