"""
Mammography Predictor
=====================

High-level inference interface for mammography detection.

Produces for each mammogram:
- Risk score + confidence interval
- Heatmap overlay
- Predicted abnormality type
- Density-adjusted risk note
- Triage label (Clear / Review / Urgent)
"""

import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from ..models.mammography_net import MammographyNet, MammographyNetOutput
from ..models.uncertainty import UncertaintyEstimator, compute_uncertainty
from ..data.preprocessing import MammogramPreprocessor
from .triage import TriageSystem, TriageResult


@dataclass
class PredictionResult:
    """Complete prediction result for a single mammogram"""
    # Risk assessment
    risk_score: float
    confidence_interval: Tuple[float, float]
    
    # Uncertainty
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    total_uncertainty: float
    
    # Localization
    cam_heatmap: np.ndarray
    
    # Classification
    abnormality_type: Optional[str]
    abnormality_probs: np.ndarray
    
    # Density
    density_class: int
    density_name: str
    
    # Triage
    triage: TriageResult
    
    # Metadata
    image_id: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'risk_score': self.risk_score,
            'ci_lower': self.confidence_interval[0],
            'ci_upper': self.confidence_interval[1],
            'epistemic_uncertainty': self.epistemic_uncertainty,
            'aleatoric_uncertainty': self.aleatoric_uncertainty,
            'total_uncertainty': self.total_uncertainty,
            'abnormality_type': self.abnormality_type,
            'abnormality_probs': self.abnormality_probs.tolist(),
            'density_class': self.density_class,
            'density_name': self.density_name,
            'triage': self.triage.to_dict(),
            'image_id': self.image_id,
        }


@dataclass
class BatchPredictionResult:
    """Prediction results for a batch of mammograms"""
    predictions: List[PredictionResult]
    
    # Aggregate statistics
    triage_distribution: Dict[str, int]
    mean_risk: float
    mean_uncertainty: float
    
    def __len__(self):
        return len(self.predictions)
    
    def __getitem__(self, idx):
        return self.predictions[idx]


class MammographyPredictor:
    """
    High-level predictor for mammography screening.
    
    Combines:
    - Model inference
    - Uncertainty estimation
    - CAM generation
    - Triage decision
    """
    
    # Abnormality names
    ABNORMALITY_NAMES = [
        'Calcification',
        'Circumscribed Mass',
        'Spiculated Mass',
        'Ill-defined Mass',
        'Architectural Distortion',
        'Asymmetry',
    ]
    
    # Density names
    DENSITY_NAMES = ['Fatty', 'Fatty-Glandular', 'Dense-Glandular']
    
    def __init__(
        self,
        model: MammographyNet,
        device: str = 'cuda',
        n_mc_samples: int = 30,
        preprocessor: Optional[MammogramPreprocessor] = None,
        triage_system: Optional[TriageSystem] = None,
    ):
        """
        Initialize predictor.
        
        Args:
            model: Trained MammographyNet model
            device: Device for inference
            n_mc_samples: Number of MC dropout samples
            preprocessor: Optional preprocessor (created if not provided)
            triage_system: Optional triage system (created if not provided)
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.n_mc_samples = n_mc_samples
        
        # Preprocessor
        self.preprocessor = preprocessor or MammogramPreprocessor()
        
        # Triage system
        self.triage_system = triage_system or TriageSystem()
        
        # Uncertainty estimator
        self.uncertainty_estimator = UncertaintyEstimator(
            model=self.model,
            n_mc_samples=n_mc_samples,
        )
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[np.ndarray, torch.Tensor, Path],
        laterality: str = 'L',
        return_cam: bool = True,
        compute_uncertainty: bool = True,
        image_id: Optional[str] = None,
    ) -> PredictionResult:
        """
        Make prediction for single mammogram.
        
        Args:
            image: Mammogram image (numpy array, tensor, or path)
            laterality: 'L' for left, 'R' for right breast
            return_cam: Whether to return CAM heatmap
            compute_uncertainty: Whether to compute uncertainty estimates
            image_id: Optional image identifier
            
        Returns:
            PredictionResult with all outputs
        """
        # Load and preprocess image
        if isinstance(image, (str, Path)):
            import cv2
            image = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        
        if isinstance(image, np.ndarray):
            # Preprocess
            result = self.preprocessor(image, laterality)
            image_tensor = torch.from_numpy(result.image).float()
            
            # Add batch and channel dimensions
            if image_tensor.dim() == 2:
                image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
            elif image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
        else:
            image_tensor = image
            if image_tensor.dim() == 2:
                image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
            elif image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
        
        image_tensor = image_tensor.to(self.device)
        
        # Get model prediction
        output = self.model(image_tensor)
        
        # Get uncertainty estimates
        if compute_uncertainty:
            uncertainty_results = self.uncertainty_estimator.estimate(image_tensor)
            epistemic_uncert = float(uncertainty_results['epistemic_std'].cpu().numpy())
            aleatoric_uncert = float(uncertainty_results['aleatoric_std'].cpu().numpy())
            total_uncert = float(uncertainty_results['total_std'].cpu().numpy())
            ci_lower = float(uncertainty_results['ci_95_lower'].cpu().numpy())
            ci_upper = float(uncertainty_results['ci_95_upper'].cpu().numpy())
            risk_score = float(uncertainty_results['mean_prediction'].cpu().numpy())
        else:
            epistemic_uncert = 0.0
            aleatoric_uncert = float(output.uncertainty_var.sqrt().cpu().numpy())
            total_uncert = aleatoric_uncert
            risk_score = float(output.malignancy_prob.cpu().numpy())
            ci_lower = max(0, risk_score - 1.96 * total_uncert)
            ci_upper = min(1, risk_score + 1.96 * total_uncert)
        
        # Get CAM heatmap
        cam_heatmap = output.cam.cpu().numpy().squeeze() if return_cam else None
        
        # Get abnormality prediction
        abnormality_probs = output.abnormality_prob.cpu().numpy().squeeze()
        abnormality_idx = int(abnormality_probs.argmax())
        abnormality_type = self.ABNORMALITY_NAMES[abnormality_idx]
        
        # Get density prediction
        density_probs = output.density_prob.cpu().numpy().squeeze()
        density_idx = int(density_probs.argmax())
        density_name = self.DENSITY_NAMES[density_idx]
        
        # Make triage decision
        triage_result = self.triage_system.triage(
            risk_score=risk_score,
            uncertainty=total_uncert,
            density=density_idx,
            abnormality_idx=abnormality_idx,
            confidence_interval=(ci_lower, ci_upper),
        )
        
        return PredictionResult(
            risk_score=risk_score,
            confidence_interval=(ci_lower, ci_upper),
            epistemic_uncertainty=epistemic_uncert,
            aleatoric_uncertainty=aleatoric_uncert,
            total_uncertainty=total_uncert,
            cam_heatmap=cam_heatmap,
            abnormality_type=abnormality_type,
            abnormality_probs=abnormality_probs,
            density_class=density_idx,
            density_name=density_name,
            triage=triage_result,
            image_id=image_id,
        )
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
        return_cam: bool = True,
        compute_uncertainty: bool = True,
        image_ids: Optional[List[str]] = None,
    ) -> BatchPredictionResult:
        """
        Make predictions for batch of mammograms.
        
        Args:
            images: Batch of images (B, 1, H, W)
            return_cam: Whether to return CAM heatmaps
            compute_uncertainty: Whether to compute uncertainty
            image_ids: Optional list of image identifiers
            
        Returns:
            BatchPredictionResult with all predictions
        """
        images = images.to(self.device)
        batch_size = images.size(0)
        
        # Get model outputs
        outputs = self.model(images)
        
        # Get uncertainty estimates for batch
        if compute_uncertainty:
            uncertainty_results = self.uncertainty_estimator.estimate(images)
        
        # Process each sample
        predictions = []
        
        for i in range(batch_size):
            if compute_uncertainty:
                epistemic_uncert = float(uncertainty_results['epistemic_std'][i].cpu().numpy())
                aleatoric_uncert = float(uncertainty_results['aleatoric_std'][i].cpu().numpy())
                total_uncert = float(uncertainty_results['total_std'][i].cpu().numpy())
                ci_lower = float(uncertainty_results['ci_95_lower'][i].cpu().numpy())
                ci_upper = float(uncertainty_results['ci_95_upper'][i].cpu().numpy())
                risk_score = float(uncertainty_results['mean_prediction'][i].cpu().numpy())
            else:
                aleatoric_uncert = float(outputs.uncertainty_var[i].sqrt().cpu().numpy())
                epistemic_uncert = 0.0
                total_uncert = aleatoric_uncert
                risk_score = float(outputs.malignancy_prob[i].cpu().numpy())
                ci_lower = max(0, risk_score - 1.96 * total_uncert)
                ci_upper = min(1, risk_score + 1.96 * total_uncert)
            
            # CAM
            cam = outputs.cam[i].cpu().numpy().squeeze() if return_cam else None
            
            # Abnormality
            abn_probs = outputs.abnormality_prob[i].cpu().numpy()
            abn_idx = int(abn_probs.argmax())
            
            # Density
            den_probs = outputs.density_prob[i].cpu().numpy()
            den_idx = int(den_probs.argmax())
            
            # Triage
            triage = self.triage_system.triage(
                risk_score=risk_score,
                uncertainty=total_uncert,
                density=den_idx,
                abnormality_idx=abn_idx,
                confidence_interval=(ci_lower, ci_upper),
            )
            
            predictions.append(PredictionResult(
                risk_score=risk_score,
                confidence_interval=(ci_lower, ci_upper),
                epistemic_uncertainty=epistemic_uncert,
                aleatoric_uncertainty=aleatoric_uncert,
                total_uncertainty=total_uncert,
                cam_heatmap=cam,
                abnormality_type=self.ABNORMALITY_NAMES[abn_idx],
                abnormality_probs=abn_probs,
                density_class=den_idx,
                density_name=self.DENSITY_NAMES[den_idx],
                triage=triage,
                image_id=image_ids[i] if image_ids else None,
            ))
        
        # Aggregate statistics
        triage_dist = self.triage_system.get_statistics([p.triage for p in predictions])
        mean_risk = np.mean([p.risk_score for p in predictions])
        mean_uncert = np.mean([p.total_uncertainty for p in predictions])
        
        return BatchPredictionResult(
            predictions=predictions,
            triage_distribution=triage_dist,
            mean_risk=mean_risk,
            mean_uncertainty=mean_uncert,
        )
    
    def save_prediction_report(
        self,
        result: PredictionResult,
        output_path: Path,
        include_cam: bool = True,
    ):
        """
        Save prediction result as report.
        
        Args:
            result: PredictionResult to save
            output_path: Path for output file
            include_cam: Whether to save CAM visualization
        """
        import json
        from .triage import format_triage_report
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save JSON report
        json_path = output_path.with_suffix('.json')
        with open(json_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        
        # Save text report
        txt_path = output_path.with_suffix('.txt')
        report = format_triage_report(result.triage, result.image_id or "N/A")
        with open(txt_path, 'w') as f:
            f.write(report)
        
        # Save CAM if requested
        if include_cam and result.cam_heatmap is not None:
            import matplotlib.pyplot as plt
            
            cam_path = output_path.with_suffix('.png')
            plt.figure(figsize=(6, 6))
            plt.imshow(result.cam_heatmap, cmap='jet')
            plt.colorbar()
            plt.title(f"CAM - Risk: {result.risk_score:.1%}")
            plt.savefig(cam_path, dpi=150, bbox_inches='tight')
            plt.close()


def load_predictor(
    checkpoint_path: Path,
    device: str = 'cuda',
    n_mc_samples: int = 30,
) -> MammographyPredictor:
    """
    Load predictor from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device for inference
        n_mc_samples: Number of MC dropout samples
        
    Returns:
        MammographyPredictor ready for inference
    """
    from ..models.mammography_net import create_model
    from ..config import get_default_config
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get config
    config = checkpoint.get('config', get_default_config())
    
    # Create model
    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return MammographyPredictor(
        model=model,
        device=device,
        n_mc_samples=n_mc_samples,
    )
