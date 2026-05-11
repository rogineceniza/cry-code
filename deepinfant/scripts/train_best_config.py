#!/usr/bin/env python3
"""
Train Phase 3 with the BEST hyperparameters based on optimization findings.

Best config:
- discomfort multiplier: 1.5 (boost without over-penalizing)
- sleepy multiplier: 1.2 (moderate boost)
- belly_pain multiplier: 1.3
- LR: 2e-5
- epochs: 30
- donate replay: 0.12
- epoch multiplier: 6.0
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

# Apply BEST configuration
CONFIG['loss_class_weight_multipliers'] = {
    'hungry': 1.0,
    'sleepy': 1.2,
    'burping': 1.0,
    'discomfort': 1.5,
    'belly_pain': 1.3
}
CONFIG['phase3_lr'] = 2e-5
CONFIG['phase3_epochs'] = 30
CONFIG['phase3_donate_replay_ratio'] = 0.12
CONFIG['phase3_epoch_size_multiplier'] = 6.0
CONFIG['dropout'] = 0.3
CONFIG['phase3_patience'] = 15

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print("="*60)
print("TRAINING WITH OPTIMIZED CONFIGURATION")
print("="*60)
print("Class weights:")
for cls, w in CONFIG['loss_class_weight_multipliers'].items():
    print(f"  {cls}: {w}")
print(f"LR: {CONFIG['phase3_lr']}")
print(f"Epochs: {CONFIG['phase3_epochs']}")
print(f"Donate replay: {CONFIG['phase3_donate_replay_ratio']}")
print()

model = run_training(phase='3')

# Evaluate on validation
print("\n" + "="*60)
print("EVALUATION")
print("="*60)

val_csv = os.path.join(CONFIG['splits_dir'], 'filipino', 'val.csv')
results = score_test_csv(model, val_csv, device)

print(f"\nFilipino Validation:")
print(f"  Macro F1: {results['macro_f1']:.4f}")
print(f"  Accuracy: {results['accuracy']:.4f}")
for i, cls in enumerate(CONFIG['label_map'].keys()):
    print(f"  {cls}: {results['f1_per_class'][i]:.4f}")

# Evaluate on test
test_csv = os.path.join(CONFIG['splits_dir'], 'filipino', 'test.csv')
results_test = score_test_csv(model, test_csv, device)

print(f"\nFilipino Test:")
print(f"  Macro F1: {results_test['macro_f1']:.4f}")
print(f"  Accuracy: {results_test['accuracy']:.4f}")
for i, cls in enumerate(CONFIG['label_map'].keys()):
    print(f"  {cls}: {results_test['f1_per_class'][i]:.4f}")

# Save results
import json
with open('best_config_results.json', 'w') as f:
    json.dump({
        'config': CONFIG['loss_class_weight_multipliers'],
        'val_macro_f1': float(results['macro_f1']),
        'test_macro_f1': float(results_test['macro_f1']),
        'val_per_class': {k: float(v) for k, v in zip(CONFIG['label_map'].keys(), results['f1_per_class'])},
        'test_per_class': {k: float(v) for k, v in zip(CONFIG['label_map'].keys(), results_test['f1_per_class'])},
    }, f, indent=2)

print("\nResults saved to: best_config_results.json")

# Restore original config
for key in original_config:
    CONFIG[key] = original_config[key]

print("Config restored.")
print("\nTo export this model to ONNX for deployment:")
print("  python cnn14/export.py --checkpoint phase3")
