#!/usr/bin/env python
"""
Train MIAS Mammography Detection Model
======================================

Usage:
    python train.py --data_dir /path/to/mias --output_dir ./outputs

Example:
    python train.py \
        --data_dir ./MIASDBv1.21 \
        --output_dir ./outputs \
        --backbone resnet18 \
        --epochs 50 \
        --batch_size 4 \
        --device cpu
"""

import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from mammography_suite.data import (
    MIASMetadataParser,
    MIASDataset,
    MammogramPreprocessor,
)
from mammography_suite.data.augmentation import get_train_transforms, get_val_transforms
from mammography_suite.models import MammographyNet
from mammography_suite.losses import MultiTaskLoss


def parse_args():
    parser = argparse.ArgumentParser(description='Train MIAS Mammography Model')
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to MIAS dataset directory')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--info_file', type=str, default='Info.txt',
                        help='MIAS info file name')
    
    # Model
    parser.add_argument('--backbone', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'convnext_tiny'],
                        help='Backbone architecture')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use ImageNet pretrained weights')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    
    # Data
    parser.add_argument('--image_size', type=int, default=512,
                        help='Input image size')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Validation split ratio')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Test split ratio')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loader workers')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use')
    
    return parser.parse_args()


def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility"""
    import random
    import os
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def compute_auc(y_true, y_pred):
    """Compute AUC-ROC"""
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(y_true, y_pred)
    except ValueError:
        return 0.5


def main():
    args = parse_args()
    
    # Set random seed
    seed_everything(args.seed)
    
    # Create output directories
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("MIAS v1.21 Mammography Detection Suite - Training")
    print("=" * 60)
    print(f"Device: {args.device}")
    
    # Parse MIAS metadata
    print("\nLoading dataset metadata...")
    data_path = Path(args.data_dir)
    parser = MIASMetadataParser(data_root=data_path)
    records = parser.parse(metadata_file=args.info_file)
    print(f"Found {len(records)} images")
    
    # Print statistics
    stats = parser.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Patient-level split
    train_ratio = 1.0 - args.val_ratio - args.test_ratio
    train_ids, val_ids, test_ids = parser.patient_level_split(
        train_ratio=train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed
    )
    
    # Get records for each split
    train_records = [r for r in records if r.patient_id in train_ids]
    val_records = [r for r in records if r.patient_id in val_ids]
    test_records = [r for r in records if r.patient_id in test_ids]
    
    print(f"\nData Split:")
    print(f"  Train: {len(train_records)} images ({len(train_ids)} patients)")
    print(f"  Val: {len(val_records)} images ({len(val_ids)} patients)")
    print(f"  Test: {len(test_records)} images ({len(test_ids)} patients)")
    
    # Create datasets
    image_size = (args.image_size, args.image_size)
    preprocessor = MammogramPreprocessor(target_size=image_size)
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)
    
    train_dataset = MIASDataset(
        records=train_records,
        image_size=image_size,
        transform=train_transform,
        preprocessor=preprocessor,
    )
    val_dataset = MIASDataset(
        records=val_records,
        image_size=image_size,
        transform=val_transform,
        preprocessor=preprocessor,
    )
    test_dataset = MIASDataset(
        records=test_records,
        image_size=image_size,
        transform=val_transform,
        preprocessor=preprocessor,
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    
    # Create model
    print("\nCreating model...")
    model = MammographyNet(
        backbone=args.backbone,
        pretrained=args.pretrained,
        dropout_rate=args.dropout,
        num_abnormality_classes=6,
        num_density_classes=3,
        image_size=image_size,
    )
    model = model.to(args.device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.backbone}")
    print(f"Trainable parameters: {n_params:,}")
    
    # Create optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )
    
    # Calculate class weights for imbalance (207 normal+benign vs 52 malignant)
    # pos_weight = num_negative / num_positive = (207+63) / 52 ≈ 5.2
    pos_weight = 5.0  # Weight malignant class higher
    
    # Loss function with class weighting
    criterion = MultiTaskLoss(
        malignancy_weight=2.0,  # Increased weight for malignancy task
        abnormality_weight=0.5,
        cam_weight=0.3,
        uncertainty_weight=0.2,
        pos_weight=pos_weight,  # Class balancing
    )
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    
    best_auc = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
    
    for epoch in range(args.epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        for batch in pbar:
            images = batch['image'].to(args.device)
            labels = batch['labels']
            targets = {
                'malignancy': labels['malignancy'].to(args.device),
                'abnormality': labels['abnormality'].to(args.device),
            }
            if 'loc_mask' in labels:
                targets['mask'] = labels['loc_mask'].to(args.device)
            if 'density' in labels:
                targets['density'] = labels['density'].to(args.device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss_dict = criterion(outputs.to_dict(), targets)
            loss = loss_dict['total']
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(args.device)
                labels = batch['labels']
                targets = {
                    'malignancy': labels['malignancy'].to(args.device),
                    'abnormality': labels['abnormality'].to(args.device),
                }
                if 'loc_mask' in labels:
                    targets['mask'] = labels['loc_mask'].to(args.device)
                if 'density' in labels:
                    targets['density'] = labels['density'].to(args.device)
                
                outputs = model(images)
                loss_dict = criterion(outputs.to_dict(), targets)
                val_loss += loss_dict['total'].item()
                
                all_preds.append(outputs.malignancy_prob.cpu().numpy())
                all_targets.append(labels['malignancy'].numpy())
        
        val_loss /= len(val_loader)
        preds = np.concatenate(all_preds)
        targets_np = np.concatenate(all_targets)
        val_auc = compute_auc(targets_np, preds)
        
        # Update scheduler
        scheduler.step()
        
        # Logging
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_auc)
        
        print(f'Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_auc={val_auc:.4f}')
        
        # Save best model
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch + 1
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
            }, checkpoint_dir / 'best_model.pt')
            print(f'  -> New best model saved! AUC: {val_auc:.4f}')
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f'\nEarly stopping at epoch {epoch+1}')
            break
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best validation AUC: {best_auc:.4f} at epoch {best_epoch}")
    print("=" * 60)
    
    # Load best model for test evaluation
    print("\nEvaluating on test set...")
    checkpoint = torch.load(checkpoint_dir / 'best_model.pt', map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            images = batch['image'].to(args.device)
            labels = batch['labels']
            outputs = model(images)
            all_preds.append(outputs.malignancy_prob.cpu().numpy())
            all_targets.append(labels['malignancy'].numpy())
    
    preds = np.concatenate(all_preds)
    targets_np = np.concatenate(all_targets)
    test_auc = compute_auc(targets_np, preds)
    
    print(f"\nTest Results:")
    print(f"  AUC: {test_auc:.4f}")
    
    # Save results
    results = {
        'best_val_auc': best_auc,
        'best_epoch': best_epoch,
        'test_auc': test_auc,
        'history': history,
    }
    
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_dir / 'results.json'}")


if __name__ == '__main__':
    main()
