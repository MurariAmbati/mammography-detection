"""
MIAS Metadata Parser
====================

Parses MIAS dataset metadata to extract:
- Patient ID
- Tissue density (FAT, GLA, DEN)
- Abnormality type (CALC, CIRC, SPIC, MISC, ARCH, ASYM)
- Severity (B=benign, M=malignant, N=normal)
- Location (x, y, radius) for weak localization
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Tuple
import pandas as pd


@dataclass
class MIASRecord:
    """Single MIAS mammogram record"""
    # Identifier
    image_id: str
    patient_id: str
    laterality: str  # 'L' or 'R'
    
    # Tissue characteristics
    density: str  # 'F', 'G', 'D'
    density_idx: int
    
    # Abnormality information
    abnormality_type: Optional[str]  # CALC, CIRC, SPIC, MISC, ARCH, ASYM
    abnormality_idx: int
    
    # Severity
    severity: str  # 'B', 'M', 'N'
    is_malignant: int  # 0 or 1
    
    # Localization (weak supervision)
    has_lesion: bool
    center_x: Optional[int]
    center_y: Optional[int]
    radius: Optional[int]
    
    # File path
    image_path: Optional[Path] = None
    
    def get_circular_mask_params(self) -> Optional[Tuple[int, int, int]]:
        """Get (x, y, radius) for creating circular mask"""
        if self.has_lesion and all(v is not None for v in [self.center_x, self.center_y, self.radius]):
            return (self.center_x, self.center_y, self.radius)
        return None


class MIASMetadataParser:
    """
    Parser for MIAS dataset metadata file (Info.txt)
    
    MIAS format (space-separated):
    REFNUM BG CLASS SEVERITY X Y RADIUS
    
    Examples:
    mdb001 G CIRC B 535 425 197
    mdb002 G NORM
    mdb003 D NORM
    """
    
    # Class mappings
    DENSITY_MAP = {'F': 0, 'G': 1, 'D': 2}
    ABNORMALITY_MAP = {
        'CALC': 0, 'CIRC': 1, 'SPIC': 2, 
        'MISC': 3, 'ARCH': 4, 'ASYM': 5, 
        'NORM': -1
    }
    SEVERITY_MAP = {'B': 0, 'M': 1, 'N': -1}
    
    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self.records: List[MIASRecord] = []
        self.patient_to_records: Dict[str, List[MIASRecord]] = {}
        
    def parse(self, metadata_file: str = "Info.txt") -> List[MIASRecord]:
        """Parse MIAS metadata file"""
        metadata_path = self.data_root / metadata_file
        
        if not metadata_path.exists():
            # Try alternate locations
            alt_paths = [
                self.data_root / "all-mias" / metadata_file,
                self.data_root / "mias" / metadata_file,
                self.data_root / "info.txt",
            ]
            for alt in alt_paths:
                if alt.exists():
                    metadata_path = alt
                    break
            else:
                raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        self.records = []
        
        with open(metadata_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                    
                record = self._parse_line(line)
                if record:
                    self.records.append(record)
        
        # Build patient mapping
        self._build_patient_mapping()
        
        return self.records
    
    def _parse_line(self, line: str) -> Optional[MIASRecord]:
        """Parse single metadata line"""
        parts = line.split()
        
        if len(parts) < 3:
            return None
            
        image_id = parts[0]
        
        # Extract patient ID and laterality from MIAS format
        # Format: mdb001lm -> patient 001, left breast, medium size
        # Filename: mdb<num><laterality><size>
        # laterality: l=left, r=right
        # size: s=small, m=medium, l=large, x=extra
        match = re.match(r'mdb(\d+)([lr])([smlx])', image_id)
        if not match:
            return None
            
        num = int(match.group(1))
        laterality_char = match.group(2).upper()
        laterality = 'L' if laterality_char == 'L' else 'R'
        
        # Patient pairs: odd=left, even=right for same patient
        patient_id = f"patient_{(num + 1) // 2:03d}"
        
        # Tissue density
        density = parts[1].upper()
        density_idx = self.DENSITY_MAP.get(density, 1)
        
        # Abnormality class
        abnormality = parts[2].upper()
        abnormality_idx = self.ABNORMALITY_MAP.get(abnormality, -1)
        
        # Check if normal
        is_normal = abnormality == 'NORM'
        
        # Severity and location
        severity = 'N'
        center_x, center_y, radius = None, None, None
        
        if not is_normal and len(parts) >= 4:
            severity = parts[3].upper()
            
            if len(parts) >= 7:
                try:
                    center_x = int(parts[4])
                    center_y = int(parts[5])
                    radius = int(parts[6])
                except (ValueError, IndexError):
                    pass
        
        is_malignant = 1 if severity == 'M' else 0
        has_lesion = center_x is not None
        
        # Find image file
        image_path = self._find_image(image_id)
        
        return MIASRecord(
            image_id=image_id,
            patient_id=patient_id,
            laterality=laterality,
            density=density,
            density_idx=density_idx,
            abnormality_type=abnormality if not is_normal else None,
            abnormality_idx=abnormality_idx,
            severity=severity,
            is_malignant=is_malignant,
            has_lesion=has_lesion,
            center_x=center_x,
            center_y=center_y,
            radius=radius,
            image_path=image_path
        )
    
    def _find_image(self, image_id: str) -> Optional[Path]:
        """Find image file for given ID"""
        # Try different extensions and locations
        extensions = ['.pgm', '.PGM', '.png', '.PNG', '.jpg', '.jpeg']
        locations = [
            self.data_root,
            self.data_root / "all-mias",
            self.data_root / "images",
        ]
        
        for loc in locations:
            for ext in extensions:
                # Try exact filename first (e.g., mdb001lm.pgm)
                path = loc / f"{image_id}{ext}"
                if path.exists():
                    return path
        
        # If not found, try to find by pattern matching (glob)
        for loc in locations:
            if loc.exists():
                # Match pattern like mdb001*.pgm
                base_id = re.match(r'(mdb\d+)', image_id)
                if base_id:
                    for ext in extensions:
                        matches = list(loc.glob(f"{base_id.group(1)}*{ext}"))
                        if matches:
                            return matches[0]
        
        return None
    
    def _build_patient_mapping(self):
        """Build mapping from patient ID to records"""
        self.patient_to_records = {}
        for record in self.records:
            if record.patient_id not in self.patient_to_records:
                self.patient_to_records[record.patient_id] = []
            self.patient_to_records[record.patient_id].append(record)
    
    def get_patient_ids(self) -> List[str]:
        """Get unique patient IDs"""
        return list(self.patient_to_records.keys())
    
    def get_paired_breasts(self, patient_id: str) -> Tuple[Optional[MIASRecord], Optional[MIASRecord]]:
        """Get left and right breast records for a patient"""
        records = self.patient_to_records.get(patient_id, [])
        
        left = next((r for r in records if r.laterality == 'L'), None)
        right = next((r for r in records if r.laterality == 'R'), None)
        
        return left, right
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        stats = {
            'total_images': len(self.records),
            'total_patients': len(self.patient_to_records),
            'malignant': sum(1 for r in self.records if r.is_malignant),
            'benign': sum(1 for r in self.records if r.severity == 'B'),
            'normal': sum(1 for r in self.records if r.severity == 'N'),
            'with_localization': sum(1 for r in self.records if r.has_lesion),
            'density_distribution': {},
            'abnormality_distribution': {},
        }
        
        # Density distribution
        for density in ['F', 'G', 'D']:
            stats['density_distribution'][density] = sum(
                1 for r in self.records if r.density == density
            )
        
        # Abnormality distribution
        for abn in ['CALC', 'CIRC', 'SPIC', 'MISC', 'ARCH', 'ASYM', 'NORM']:
            count = sum(
                1 for r in self.records 
                if (r.abnormality_type == abn) or (abn == 'NORM' and r.abnormality_type is None)
            )
            stats['abnormality_distribution'][abn] = count
        
        return stats
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert records to pandas DataFrame"""
        data = []
        for r in self.records:
            data.append({
                'image_id': r.image_id,
                'patient_id': r.patient_id,
                'laterality': r.laterality,
                'density': r.density,
                'density_idx': r.density_idx,
                'abnormality_type': r.abnormality_type,
                'abnormality_idx': r.abnormality_idx,
                'severity': r.severity,
                'is_malignant': r.is_malignant,
                'has_lesion': r.has_lesion,
                'center_x': r.center_x,
                'center_y': r.center_y,
                'radius': r.radius,
                'image_path': str(r.image_path) if r.image_path else None
            })
        
        return pd.DataFrame(data)
    
    def patient_level_split(
        self, 
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify_by: str = 'malignancy_and_density',
        random_seed: int = 42
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Split patients into train/val/test ensuring no data leakage.
        Stratifies by malignancy status and density.
        """
        import numpy as np
        from sklearn.model_selection import train_test_split
        
        np.random.seed(random_seed)
        
        patient_ids = self.get_patient_ids()
        
        # Create stratification labels per patient
        patient_labels = []
        for pid in patient_ids:
            records = self.patient_to_records[pid]
            
            # Patient is malignant if any breast is malignant
            has_malignant = any(r.is_malignant for r in records)
            
            # Get dominant density
            densities = [r.density for r in records]
            dominant_density = max(set(densities), key=densities.count)
            
            # Combined stratification label
            label = f"{'M' if has_malignant else 'B'}_{dominant_density}"
            patient_labels.append(label)
        
        # First split: train vs (val + test)
        train_ids, temp_ids, train_labels, temp_labels = train_test_split(
            patient_ids, patient_labels,
            train_size=train_ratio,
            stratify=patient_labels,
            random_state=random_seed
        )
        
        # Second split: val vs test
        relative_val_ratio = val_ratio / (val_ratio + test_ratio)
        val_ids, test_ids = train_test_split(
            temp_ids,
            train_size=relative_val_ratio,
            stratify=temp_labels,
            random_state=random_seed
        )
        
        return train_ids, val_ids, test_ids


def create_label_dataframe(records: List[MIASRecord]) -> pd.DataFrame:
    """
    Create comprehensive label DataFrame for training.
    
    Labels constructed:
    - malignancy (binary): screening target
    - abnormality type: multi-task learning
    - (x, y, r): weak localization
    - tissue density: subgroup calibration
    - patient_id: leakage-safe splitting
    """
    data = []
    
    for r in records:
        # Create one-hot encoding for abnormality
        abn_onehot = [0] * 6
        if r.abnormality_idx >= 0:
            abn_onehot[r.abnormality_idx] = 1
        
        # Density one-hot
        density_onehot = [0] * 3
        density_onehot[r.density_idx] = 1
        
        data.append({
            # Identifiers
            'image_id': r.image_id,
            'patient_id': r.patient_id,
            'laterality': r.laterality,
            'image_path': str(r.image_path) if r.image_path else None,
            
            # Primary target
            'malignancy': r.is_malignant,
            
            # Abnormality classification
            'abnormality_idx': r.abnormality_idx,
            'abnormality_CALC': abn_onehot[0],
            'abnormality_CIRC': abn_onehot[1],
            'abnormality_SPIC': abn_onehot[2],
            'abnormality_MISC': abn_onehot[3],
            'abnormality_ARCH': abn_onehot[4],
            'abnormality_ASYM': abn_onehot[5],
            
            # Weak localization
            'has_lesion': int(r.has_lesion),
            'center_x': r.center_x,
            'center_y': r.center_y,
            'radius': r.radius,
            
            # Density for subgroup calibration
            'density_idx': r.density_idx,
            'density_FAT': density_onehot[0],
            'density_GLA': density_onehot[1],
            'density_DEN': density_onehot[2],
        })
    
    return pd.DataFrame(data)
