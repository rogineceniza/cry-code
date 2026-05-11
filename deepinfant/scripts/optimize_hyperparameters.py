#!/usr/bin/env python3
"""
Hyperparameter Optimization for PhilCry Phase 3 (Filipino Fine-tuning)

Searches over key hyperparameters that affect Filipino adaptation performance.
Each trial runs Phase 3 training and evaluates on Filipino validation set.

Usage:
    cd deepinfant
    source .venv/bin/activate
    python scripts/optimize_hyperparameters.py --n-trials 10 --metric macro_f1
"""

import os
import sys
import json
import copy
import argparse
import itertools
from pathlib import Path
from datetime import datetime
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG
from train import run_training
from evaluate import score_test_csv
from model import DeepInfantModel


# Define search space for hyperparameters
SEARCH_SPACE = {
    'phase3_lr': [1e-5, 2e-5, 5e-5],
    'phase3_donate_replay_ratio': [0.0, 0.12, 0.20],
    'dropout': [0.2, 0.3, 0.5],
    'phase3_epoch_size_multiplier': [3.0, 6.0],
    'aug_phase3_bg_noise_prob': [0.4, 0.7],
    'phase3_epochs': [20, 30],  # Reduced from 40 for faster trials
}

# Loss class weight multipliers to try
# FIX: discomfort gets LOW auto-weight (0.65) because it's most frequent
# So we BOOST discomfort with high multipliers
LOSS_WEIGHT_CONFIGS = [
    # Config 1: Uniform (baseline)
    {'hungry': 1.0, 'sleepy': 1.0, 'burping': 1.0, 'discomfort': 1.0, 'belly_pain': 1.0},
    # Config 2: Boost discomfort significantly (currently 0.65 weight, needs help)
    {'hungry': 1.0, 'sleepy': 1.0, 'burping': 1.0, 'discomfort': 2.5, 'belly_pain': 1.0},
    # Config 3: Boost discomfort + belly_pain (both struggling)
    {'hungry': 1.0, 'sleepy': 1.0, 'burping': 1.0, 'discomfort': 2.0, 'belly_pain': 1.5},
    # Config 4: Reduce sleepy over-prediction (model predicts sleepy too much)
    {'hungry': 1.2, 'sleepy': 0.5, 'burping': 1.2, 'discomfort': 2.0, 'belly_pain': 1.2},
    # Config 5: Heavy discomfort focus
    {'hungry': 1.0, 'sleepy': 0.8, 'burping': 1.0, 'discomfort': 3.0, 'belly_pain': 1.0},
]


def create_grid_search(n_trials=None):
    """Create grid search combinations or random subset."""
    keys = list(SEARCH_SPACE.keys())
    values = [SEARCH_SPACE[k] for k in keys]
    
    all_combos = list(itertools.product(*values))
    
    # Add loss weight configs
    full_grid = []
    for combo in all_combos:
        params = dict(zip(keys, combo))
        for loss_weights in LOSS_WEIGHT_CONFIGS:
            p = copy.deepcopy(params)
            p['loss_class_weight_multipliers'] = loss_weights
            full_grid.append(p)
    
    if n_trials and n_trials < len(full_grid):
        # Random subset
        indices = np.random.choice(len(full_grid), n_trials, replace=False)
        return [full_grid[i] for i in indices]
    
    return full_grid


def run_trial(params, trial_num, total_trials, metric='macro_f1'):
    """Run a single hyperparameter trial."""
    print(f"\n{'='*60}")
    print(f"TRIAL {trial_num}/{total_trials}")
    print(f"{'='*60}")
    print("Parameters:")
    for k, v in params.items():
        print(f"  {k}: {v}")
    
    # Save original config
    original_config = copy.deepcopy(CONFIG)
    
    # Apply parameters
    for key, value in params.items():
        if key == 'loss_class_weight_multipliers':
            CONFIG[key] = value
        else:
            CONFIG[key] = value
    
    # Create trial-specific checkpoint directory
    trial_ckpt_dir = os.path.join(CONFIG['checkpoints_dir'], f"trial_{trial_num:03d}")
    os.makedirs(trial_ckpt_dir, exist_ok=True)
    
    # Temporarily override checkpoints dir
    original_ckpt_dir = CONFIG['checkpoints_dir']
    CONFIG['checkpoints_dir'] = trial_ckpt_dir
    
    # Copy phase2 checkpoint to trial dir so Phase 3 can load it
    phase2_src = os.path.join(original_ckpt_dir, 'phase2_best.pth')
    phase2_dst = os.path.join(trial_ckpt_dir, 'phase2_best.pth')
    if os.path.exists(phase2_src) and not os.path.exists(phase2_dst):
        import shutil
        shutil.copy2(phase2_src, phase2_dst)
        print(f"  Copied Phase 2 checkpoint to trial dir")
    
    try:
        # Run Phase 3 training
        print(f"\nRunning Phase 3 training...")
        model = run_training(phase='3')
        
        # Evaluate on Filipino validation set
        filipino_val_csv = os.path.join(CONFIG['splits_dir'], 'filipino', 'val.csv')
        if not os.path.exists(filipino_val_csv):
            print(f"WARNING: Filipino val CSV not found: {filipino_val_csv}")
            print("Skipping evaluation for this trial.")
            return None
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results = score_test_csv(model, filipino_val_csv, device)
        
        score = results[metric]
        print(f"\nTrial {trial_num} Results:")
        print(f"  {metric}: {score:.4f}")
        print(f"  Accuracy: {results['accuracy']:.4f}")
        print(f"  Weighted F1: {results['weighted_f1']:.4f}")
        
        return {
            'trial': trial_num,
            'params': params,
            'score': float(score),
            'accuracy': float(results['accuracy']),
            'weighted_f1': float(results['weighted_f1']),
            'macro_f1': float(results['macro_f1']),
            'f1_per_class': {k: float(v) for k, v in zip(
                CONFIG['label_map'].keys(), 
                results['f1_per_class']
            )},
            'checkpoint_dir': trial_ckpt_dir,
        }
        
    except Exception as e:
        print(f"ERROR in trial {trial_num}: {e}")
        import traceback
        traceback.print_exc()
        return None
        
    finally:
        # Restore original config
        for key in original_config:
            CONFIG[key] = original_config[key]
        CONFIG['checkpoints_dir'] = original_ckpt_dir


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter Optimization for PhilCry")
    parser.add_argument('--n-trials', type=int, default=10, 
                        help='Number of trials (random subset of grid)')
    parser.add_argument('--metric', type=str, default='macro_f1',
                        choices=['macro_f1', 'accuracy', 'weighted_f1'],
                        help='Metric to optimize')
    parser.add_argument('--output', type=str, default='hyperopt_results.json',
                        help='Output file for results')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("="*60)
    print("PhilCry Hyperparameter Optimization")
    print("="*60)
    print(f"Metric: {args.metric}")
    print(f"Trials: {args.n_trials}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print()
    
    # Check prerequisites
    filipino_val = os.path.join(CONFIG['splits_dir'], 'filipino', 'val.csv')
    if not os.path.exists(filipino_val):
        print(f"ERROR: Filipino validation data not found: {filipino_val}")
        print("Please run data preprocessing and splitting first.")
        sys.exit(1)
    
    phase2_ckpt = os.path.join(CONFIG['checkpoints_dir'], 'phase2_best.pth')
    if not os.path.exists(phase2_ckpt):
        print(f"WARNING: Phase 2 checkpoint not found: {phase2_ckpt}")
        print("Phase 3 training will start from scratch (not recommended).")
    
    # Create grid
    grid = create_grid_search(args.n_trials)
    print(f"Search space size: {len(grid)} combinations")
    print(f"Running {min(args.n_trials, len(grid))} trials")
    print()
    
    # Run trials
    results = []
    best_score = -float('inf')
    best_trial = None
    
    for i, params in enumerate(grid[:args.n_trials], 1):
        result = run_trial(params, i, min(args.n_trials, len(grid)), args.metric)
        
        if result is not None:
            results.append(result)
            
            if result['score'] > best_score:
                best_score = result['score']
                best_trial = result
                print(f"\n*** NEW BEST: {args.metric}={best_score:.4f} ***")
    
    # Save results
    output_path = os.path.join(CONFIG['project_root'], args.output)
    with open(output_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'metric': args.metric,
            'best_trial': best_trial,
            'all_trials': results,
            'search_space': SEARCH_SPACE,
        }, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {output_path}")
    print()
    
    if best_trial:
        print(f"Best Trial: {best_trial['trial']}")
        print(f"Best {args.metric}: {best_trial['score']:.4f}")
        print("Best Parameters:")
        for k, v in best_trial['params'].items():
            print(f"  {k}: {v}")
        print()
        print("Per-class F1 scores:")
        for cls, f1 in best_trial['f1_per_class'].items():
            print(f"  {cls}: {f1:.4f}")
    else:
        print("No successful trials completed.")
    
    return best_trial


if __name__ == '__main__':
    main()
