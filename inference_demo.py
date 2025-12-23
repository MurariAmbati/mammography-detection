#!/usr/bin/env python3
"""
MIAS Mammography Detection - Inference Demo
"""

import torch
import numpy as np
import cv2
import os
from mammography_suite.models.mammography_net import MammographyNet

# Config
IMAGE_SIZE = 224

def main():
    # Load model
    print("Loading model...")
    model = MammographyNet(
        backbone='resnet18',
        image_size=IMAGE_SIZE,
        pretrained=False
    )

    checkpoint = torch.load('outputs/checkpoints/best_model.pt', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully!\n")

    # Get some test images
    data_dir = 'MIASDBv1.21'
    info_file = os.path.join(data_dir, 'Info.txt')

    # Parse samples - get a mix of normal, benign, malignant
    malignant_samples = []
    benign_samples = []
    normal_samples = []

    with open(info_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                img_id = parts[0]
                abnormality = parts[2] if len(parts) > 2 else 'NORM'
                severity = parts[3] if len(parts) > 3 and parts[3] in ['B', 'M'] else 'N'
                
                if severity == 'M' and len(malignant_samples) < 5:
                    malignant_samples.append((img_id, abnormality, severity))
                elif severity == 'B' and len(benign_samples) < 5:
                    benign_samples.append((img_id, abnormality, severity))
                elif abnormality == 'NORM' and len(normal_samples) < 5:
                    normal_samples.append((img_id, abnormality, 'N'))

    samples = malignant_samples + benign_samples + normal_samples

    print("=" * 70)
    print("MIAS Mammography Detection - Inference Results")
    print("=" * 70)
    
    # Try different thresholds
    for threshold in [0.5, 0.35, 0.30]:
        print(f"\n>>> Threshold: {threshold}")
        print(f"{'Image':<12} {'Type':<8} {'Actual':<10} {'Prob':<8} {'Prediction':<12} {'Match'}")
        print("-" * 70)

        correct = 0
        total = 0
        tp, fp, tn, fn = 0, 0, 0, 0

        for img_id, abnormality, severity in samples:
            # Find image file
            img_path = None
            for fname in os.listdir(data_dir):
                if fname.lower().startswith(img_id.lower()) and fname.lower().endswith('.pgm'):
                    img_path = os.path.join(data_dir, fname)
                    break
            
            if not img_path or not os.path.exists(img_path):
                continue
            
            # Load and preprocess image
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            # Resize
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            img = (img - 0.5) / 0.5
            
            # To tensor
            img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            
            # Inference
            with torch.no_grad():
                output = model(img_tensor)
                prob = output.malignancy_prob.item()
            
            # Ground truth
            is_malignant = severity == 'M'
            actual = 'Malignant' if is_malignant else ('Benign' if severity == 'B' else 'Normal')
            pred = 'Malignant' if prob > threshold else 'Non-Malig'
            
            # Check if prediction matches
            pred_positive = prob > threshold
            actual_positive = is_malignant
            match = '✓' if pred_positive == actual_positive else '✗'
            
            if pred_positive == actual_positive:
                correct += 1
            total += 1
            
            # Confusion matrix
            if pred_positive and actual_positive:
                tp += 1
            elif pred_positive and not actual_positive:
                fp += 1
            elif not pred_positive and not actual_positive:
                tn += 1
            else:
                fn += 1
            
            print(f"{img_id:<12} {abnormality:<8} {actual:<10} {prob:.4f}   {pred:<12} {match}")

        print("-" * 70)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"Accuracy: {correct}/{total} ({100*correct/total:.1f}%) | Sensitivity: {sensitivity:.2f} | Specificity: {specificity:.2f}")
    
    print("=" * 70)


if __name__ == '__main__':
    main()
