"""
Triage System for Screening
===========================

This is DECISION SUPPORT, not diagnosis.

Triage logic based on risk and uncertainty:

| Risk     | Uncertainty | Output  |
|----------|-------------|---------|
| low      | low         | Clear   |
| moderate | any         | Review  |
| high     | low         | Urgent  |
| any      | high        | Review  |

Rationale:
- False reassurance is worse than false alarm in screening
- Model must know when to abstain (high uncertainty → Review)
- High confidence malignant → needs immediate attention
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
from enum import Enum


class TriageCategory(Enum):
    """Triage categories for screening"""
    CLEAR = "Clear"       # Low risk, low uncertainty
    REVIEW = "Review"     # Moderate risk or high uncertainty
    URGENT = "Urgent"     # High risk, low uncertainty


# Constants for clarity
TRIAGE_CLEAR = TriageCategory.CLEAR
TRIAGE_REVIEW = TriageCategory.REVIEW
TRIAGE_URGENT = TriageCategory.URGENT


@dataclass
class TriageResult:
    """Result of triage decision"""
    category: TriageCategory
    risk_score: float
    uncertainty: float
    confidence_interval: tuple  # (lower, upper)
    reasoning: str
    abnormality_type: Optional[str]
    density_note: Optional[str]
    
    def to_dict(self) -> Dict:
        return {
            'triage': self.category.value,
            'risk_score': self.risk_score,
            'uncertainty': self.uncertainty,
            'ci_lower': self.confidence_interval[0],
            'ci_upper': self.confidence_interval[1],
            'reasoning': self.reasoning,
            'abnormality_type': self.abnormality_type,
            'density_note': self.density_note,
        }


class TriageSystem:
    """
    Screening triage system.
    
    Outputs triage decisions based on:
    - Malignancy risk score
    - Epistemic uncertainty (model confidence)
    - Tissue density (affects sensitivity)
    - Abnormality type (clinical context)
    """
    
    # Abnormality type names
    ABNORMALITY_NAMES = {
        0: 'Calcification',
        1: 'Circumscribed Mass',
        2: 'Spiculated Mass',
        3: 'Ill-defined Mass',
        4: 'Architectural Distortion',
        5: 'Asymmetry',
    }
    
    # Density names
    DENSITY_NAMES = {
        0: 'Fatty',
        1: 'Fatty-Glandular',
        2: 'Dense-Glandular',
    }
    
    # Density sensitivity notes
    DENSITY_NOTES = {
        0: 'Fatty tissue - good sensitivity',
        1: 'Moderately dense tissue - adequate sensitivity',
        2: 'Dense tissue - reduced sensitivity, recommend additional imaging if clinically indicated',
    }
    
    def __init__(
        self,
        risk_low_threshold: float = 0.3,
        risk_high_threshold: float = 0.7,
        uncertainty_threshold: float = 0.15,
        use_density_adjustment: bool = True,
    ):
        """
        Initialize triage system.
        
        Args:
            risk_low_threshold: Below this = low risk
            risk_high_threshold: Above this = high risk
            uncertainty_threshold: Above this = high uncertainty
            use_density_adjustment: Adjust uncertainty for dense tissue
        """
        self.risk_low = risk_low_threshold
        self.risk_high = risk_high_threshold
        self.uncertainty_threshold = uncertainty_threshold
        self.use_density_adjustment = use_density_adjustment
        
        # Density-based uncertainty adjustment factors
        self.density_adjustment = {
            0: 1.0,   # FAT - no adjustment
            1: 1.1,   # GLA - slight increase
            2: 1.3,   # DEN - significant increase
        }
    
    def triage(
        self,
        risk_score: float,
        uncertainty: float,
        density: Optional[int] = None,
        abnormality_idx: Optional[int] = None,
        confidence_interval: Optional[tuple] = None,
    ) -> TriageResult:
        """
        Make triage decision for single mammogram.
        
        Args:
            risk_score: Malignancy risk probability [0, 1]
            uncertainty: Uncertainty estimate (e.g., std from MC dropout)
            density: Tissue density class (0=FAT, 1=GLA, 2=DEN)
            abnormality_idx: Predicted abnormality type index
            confidence_interval: (lower, upper) bounds
            
        Returns:
            TriageResult with decision and reasoning
        """
        # Adjust uncertainty for density if enabled
        adjusted_uncertainty = uncertainty
        density_note = None
        
        if self.use_density_adjustment and density is not None:
            adjustment = self.density_adjustment.get(density, 1.0)
            adjusted_uncertainty = uncertainty * adjustment
            density_note = self.DENSITY_NOTES.get(density)
        
        # Determine risk level
        if risk_score < self.risk_low:
            risk_level = 'low'
        elif risk_score > self.risk_high:
            risk_level = 'high'
        else:
            risk_level = 'moderate'
        
        # Determine uncertainty level
        uncertainty_high = adjusted_uncertainty > self.uncertainty_threshold
        
        # Triage logic
        if risk_level == 'high' and not uncertainty_high:
            category = TRIAGE_URGENT
            reasoning = f"High risk ({risk_score:.1%}) with confident prediction"
        elif risk_level == 'low' and not uncertainty_high:
            category = TRIAGE_CLEAR
            reasoning = f"Low risk ({risk_score:.1%}) with confident prediction"
        else:
            category = TRIAGE_REVIEW
            if uncertainty_high:
                reasoning = f"High uncertainty ({adjusted_uncertainty:.3f}) - recommend human review"
            else:
                reasoning = f"Moderate risk ({risk_score:.1%}) - recommend human review"
        
        # Add abnormality type info
        abnormality_type = None
        if abnormality_idx is not None and abnormality_idx >= 0:
            abnormality_type = self.ABNORMALITY_NAMES.get(abnormality_idx)
            if abnormality_type:
                reasoning += f". Suspected {abnormality_type.lower()}"
        
        # Default confidence interval
        if confidence_interval is None:
            confidence_interval = (
                max(0, risk_score - 1.96 * uncertainty),
                min(1, risk_score + 1.96 * uncertainty)
            )
        
        return TriageResult(
            category=category,
            risk_score=risk_score,
            uncertainty=adjusted_uncertainty,
            confidence_interval=confidence_interval,
            reasoning=reasoning,
            abnormality_type=abnormality_type,
            density_note=density_note,
        )
    
    def triage_batch(
        self,
        risk_scores: Union[np.ndarray, torch.Tensor],
        uncertainties: Union[np.ndarray, torch.Tensor],
        densities: Optional[Union[np.ndarray, torch.Tensor]] = None,
        abnormality_indices: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> List[TriageResult]:
        """
        Make triage decisions for a batch.
        
        Args:
            risk_scores: Array of risk scores
            uncertainties: Array of uncertainties
            densities: Optional array of density classes
            abnormality_indices: Optional array of abnormality indices
            
        Returns:
            List of TriageResult objects
        """
        risk_scores = self._to_numpy(risk_scores)
        uncertainties = self._to_numpy(uncertainties)
        
        if densities is not None:
            densities = self._to_numpy(densities)
        if abnormality_indices is not None:
            abnormality_indices = self._to_numpy(abnormality_indices)
        
        results = []
        for i in range(len(risk_scores)):
            result = self.triage(
                risk_score=float(risk_scores[i]),
                uncertainty=float(uncertainties[i]),
                density=int(densities[i]) if densities is not None else None,
                abnormality_idx=int(abnormality_indices[i]) if abnormality_indices is not None else None,
            )
            results.append(result)
        
        return results
    
    def get_statistics(
        self,
        results: List[TriageResult],
    ) -> Dict[str, int]:
        """Get triage distribution statistics"""
        stats = {
            'Clear': 0,
            'Review': 0,
            'Urgent': 0,
            'total': len(results),
        }
        
        for result in results:
            stats[result.category.value] += 1
        
        return stats
    
    @staticmethod
    def _to_numpy(x) -> np.ndarray:
        """Convert to numpy array"""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().flatten()
        return np.asarray(x).flatten()


class PairedTriageSystem(TriageSystem):
    """
    Triage system for paired breast analysis.
    
    Uses asymmetry between breasts as additional signal.
    """
    
    def __init__(
        self,
        risk_low_threshold: float = 0.3,
        risk_high_threshold: float = 0.7,
        uncertainty_threshold: float = 0.15,
        asymmetry_weight: float = 0.2,
    ):
        super().__init__(
            risk_low_threshold,
            risk_high_threshold,
            uncertainty_threshold,
        )
        self.asymmetry_weight = asymmetry_weight
    
    def triage_pair(
        self,
        left_risk: float,
        right_risk: float,
        left_uncertainty: float,
        right_uncertainty: float,
        asymmetry_score: float,
        left_density: Optional[int] = None,
        right_density: Optional[int] = None,
    ) -> Dict[str, TriageResult]:
        """
        Triage both breasts with asymmetry consideration.
        
        Args:
            left_risk: Left breast risk score
            right_risk: Right breast risk score
            left_uncertainty: Left breast uncertainty
            right_uncertainty: Right breast uncertainty
            asymmetry_score: Asymmetry score from model
            left_density: Left breast density
            right_density: Right breast density
            
        Returns:
            Dict with 'left', 'right', and 'patient' triage results
        """
        # Adjust risks based on asymmetry
        risk_diff = abs(left_risk - right_risk)
        asymmetry_adjustment = asymmetry_score * self.asymmetry_weight
        
        # Higher asymmetry → more suspicious
        if risk_diff > 0.3:
            # Significant difference between breasts
            higher_risk = max(left_risk, right_risk)
            if left_risk > right_risk:
                left_risk = min(1.0, left_risk + asymmetry_adjustment)
            else:
                right_risk = min(1.0, right_risk + asymmetry_adjustment)
        
        # Triage each breast
        left_result = self.triage(
            left_risk, left_uncertainty, left_density
        )
        right_result = self.triage(
            right_risk, right_uncertainty, right_density
        )
        
        # Patient-level triage (most urgent)
        patient_category = max(
            left_result.category,
            right_result.category,
            key=lambda x: [TRIAGE_CLEAR, TRIAGE_REVIEW, TRIAGE_URGENT].index(x)
        )
        
        patient_result = TriageResult(
            category=patient_category,
            risk_score=max(left_risk, right_risk),
            uncertainty=max(left_uncertainty, right_uncertainty),
            confidence_interval=(0, 0),  # Placeholder
            reasoning=f"Based on {'left' if left_risk > right_risk else 'right'} breast",
            abnormality_type=left_result.abnormality_type or right_result.abnormality_type,
            density_note=None,
        )
        
        return {
            'left': left_result,
            'right': right_result,
            'patient': patient_result,
        }


def format_triage_report(
    result: TriageResult,
    image_id: str = "N/A",
) -> str:
    """
    Format triage result as human-readable report.
    
    Args:
        result: TriageResult object
        image_id: Image identifier
        
    Returns:
        Formatted string report
    """
    report = []
    report.append("=" * 50)
    report.append("MAMMOGRAPHY SCREENING TRIAGE REPORT")
    report.append("=" * 50)
    report.append(f"Image ID: {image_id}")
    report.append("")
    
    # Main triage category with visual indicator
    category_symbols = {
        TRIAGE_CLEAR: "✓ CLEAR",
        TRIAGE_REVIEW: "⚠ REVIEW RECOMMENDED",
        TRIAGE_URGENT: "⚠ URGENT - PRIORITY REVIEW",
    }
    report.append(f"TRIAGE: {category_symbols.get(result.category, result.category.value)}")
    report.append("")
    
    # Risk assessment
    report.append("RISK ASSESSMENT")
    report.append("-" * 30)
    report.append(f"  Malignancy Risk: {result.risk_score:.1%}")
    report.append(f"  95% CI: [{result.confidence_interval[0]:.1%}, {result.confidence_interval[1]:.1%}]")
    report.append(f"  Model Uncertainty: {result.uncertainty:.3f}")
    report.append("")
    
    # Clinical findings
    report.append("FINDINGS")
    report.append("-" * 30)
    if result.abnormality_type:
        report.append(f"  Suspected Abnormality: {result.abnormality_type}")
    else:
        report.append("  No specific abnormality detected")
    report.append("")
    
    # Density note
    if result.density_note:
        report.append("TISSUE DENSITY NOTE")
        report.append("-" * 30)
        report.append(f"  {result.density_note}")
        report.append("")
    
    # Reasoning
    report.append("REASONING")
    report.append("-" * 30)
    report.append(f"  {result.reasoning}")
    report.append("")
    
    # Disclaimer
    report.append("=" * 50)
    report.append("DISCLAIMER: This is a computer-aided screening tool.")
    report.append("Final diagnosis must be made by a qualified radiologist.")
    report.append("=" * 50)
    
    return "\n".join(report)
