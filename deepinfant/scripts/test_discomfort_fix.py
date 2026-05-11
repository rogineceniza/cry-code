#!/usr/bin/env python3
"""
Quick test: Train Phase 3 with discomfort-boosted weights
Run this first to verify the fix before full hyperparameter optimization.
"""

import os
import sys
import copy
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG
from train import run_training
from evaluate import score_test_csv
from model import DeepInfantModel

# Save original config
original_config = copy.deepcopy(CONFIG)

# Apply discomfort-boost configuration
CONFIG['loss_class_weight_multipliers'] = {
    'hungry': 1.2, 'sleepy': 0.5, 'burping': 1.2, 'discomfort': 2.0, 'belly_pain': 1.2
}
CONFIG['phase3_lr'] = 2e-5
CONFIG['phase3_epochs'] = 20  # Quick test
CONFIG['phase3_donate_replay_ratio'] = 0.0  # Pure Filipino for this test
CONFIG['phase3_epoch_size_multiplier'] = 6.0

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print("Testing discomfort-boosted configuration...")

model = run_training(phase='3')

# Evaluate
val_csv = os.path.join(CONFIG['splits_dir'], 'filipino', 'val.csv')
results = score_test_csv(model, val_csv, device)

print("\n" + "="*60)
print("QUICK TEST RESULTS")
print("="*60)
print(f"Macro F1: {results['macro_f1']:.4f}")
print(f"Accuracy: {results['accuracy']:.4f}")
print("\nPer-class F1:")
for i, cls in enumerate(CONFIG['label_map'].keys()):
    print(f"  {cls}: {results['f1_per_class'][i]:.4f}")

# Restore config
for key in original_config:
    CONFIG[key] = original_config[key]

print("\nConfig restored. If discomfort F1 > 0, the fix works!")
