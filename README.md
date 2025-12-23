# MIAS v1.21 Mammography Detection Suite

A screening triage + localization + uncertainty system designed under small-data constraints for mammography research.

> ⚠️ **Disclaimer**: This is a research tool for academic use, NOT a diagnostic system.

## Core Capabilities

| Task | Output | Supervision |
|------|--------|-------------|
| Exam-level malignancy risk | p(Malignant) ∈ [0,1] | Full |
| Weakly supervised lesion localization | Class Activation Map | Point-radius |
| Morphology classification | 6-class abnormality | Full |
| Density-aware calibration | Calibrated CI | Full |

## Technical Novelties

- **Weakly supervised lesion localization** using only (x, y, radius) labels
- **Asymmetry-aware** bilateral breast reasoning
- **Density-conditioned** uncertainty calibration
- **Multi-task** morphology + malignancy learning
- **Screening-oriented triage** (Clear/Review/Urgent) rather than binary diagnosis

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│              ResNet-18/34 Backbone (ImageNet)            │
│                     (1-channel input)                    │
└─────────────────────────┬────────────────────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
   ┌──────────┐    ┌──────────┐    ┌──────────┐
   │Malignancy│    │Abnormality│    │   CAM    │
   │  Head    │    │   Head    │    │  Head    │
   │ (binary) │    │ (6-class) │    │(heatmap) │
   └──────────┘    └──────────┘    └──────────┘
         │                │                │
         └────────────────┼────────────────┘
                          ▼
                  ┌──────────────┐
                  │ Uncertainty  │
                  │    Head      │
                  │(heteroscedas)│
                  └──────────────┘
```

## Installation

```bash
# Clone the repository
cd mammography\ detection

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py \
    --data_dir /path/to/mias \
    --output_dir ./outputs \
    --backbone resnet18 \
    --epochs 100 \
    --batch_size 8 \
    --lr 1e-4
```

### Inference

```python
from mammography_suite.inference import load_predictor

# Load trained model
predictor = load_predictor('outputs/checkpoints/best_model.pt')

# Make prediction
result = predictor.predict('mammogram.pgm', laterality='L')

print(f"Risk Score: {result.risk_score:.1%}")
print(f"95% CI: [{result.confidence_interval[0]:.1%}, {result.confidence_interval[1]:.1%}]")
print(f"Triage: {result.triage.category}")
print(f"Abnormality: {result.abnormality_type}")
```

## Triage Logic

| Risk Score | Uncertainty | → Category |
|------------|-------------|------------|
| < 20% | low | Clear |
| < 20% | high | Review |
| 20-50% | any | Review |
| > 50% | any | Urgent |
| > 70% | low | Urgent |

## Data Format

Expects MIAS dataset format:
```
mias/
├── Info.txt          # Metadata file
├── mdb001.pgm        # Mammogram images
├── mdb002.pgm
└── ...
```

## Module Structure

```
mammography_suite/
├── config.py           # Configuration dataclasses
├── data/               # Data loading and preprocessing
│   ├── label_parser.py     # MIAS metadata parser
│   ├── preprocessing.py    # Image preprocessing
│   ├── augmentation.py     # Data augmentation
│   └── dataset.py          # PyTorch datasets
├── models/             # Neural network architectures
│   ├── backbone.py         # CNN backbones
│   ├── heads.py            # Task-specific heads
│   ├── mammography_net.py  # Main model
│   ├── asymmetry.py        # Bilateral asymmetry
│   └── uncertainty.py      # MC Dropout, ensembles
├── losses/             # Loss functions
│   ├── multi_task_loss.py  # Combined multi-task loss
│   └── cam_alignment.py    # Weak supervision losses
├── evaluation/         # Metrics and evaluation
│   ├── metrics.py          # AUC, sensitivity, etc.
│   ├── calibration.py      # ECE, calibration curves
│   └── visualization.py    # Plotting utilities
├── inference/          # Prediction pipeline
│   ├── triage.py           # Triage decision system
│   └── predictor.py        # High-level predictor
└── training/           # Training utilities
    ├── trainer.py          # Main training loop
    ├── scheduler.py        # LR schedulers
    └── utils.py            # Helper functions
```

## Metrics

Primary metrics for evaluation:
- **AUC-ROC**: Area under ROC curve for malignancy detection
- **Sensitivity @ 90% Specificity**: Clinical operating point
- **Expected Calibration Error (ECE)**: Probability calibration
- **Localization IoU**: CAM vs ground truth (when available)

## Citation

If you use this code in your research, please cite:

```bibtex
@software{mias_detection_suite,
    title={MIAS v1.21 Mammography Detection Suite},
    year={2024},
    description={Screening triage and localization system for mammography}
}
```

## License

This project is for research purposes only.
