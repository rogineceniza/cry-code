#!/usr/bin/env python3
"""
Advanced Synthetic Data Augmentation for Infant Cry Classification

What this script does
---------------------
Generates synthetic training samples using multiple augmentation strategies
to balance class distributions and improve model generalization.

Strategies
----------
1. Pitch shifting (±2 semitones)
2. Time stretching (0.8x - 1.2x)
3. Time shifting (circular shift)
4. Dynamic range compression
5. Background noise mixing (if available)
6. Sample mixing (mix two cries from same class)
7. SpecAugment-style frequency masking

Usage
-----
    cd deepinfant
    source .venv/bin/activate
    
    # Balance classes using augmentation
    python scripts/augment_dataset.py --balance
    
    # Generate N augmentations per sample
    python scripts/augment_dataset.py --multiplier 5
    
    # Specific augmentation types
    python scripts/augment_dataset.py --augment-types pitch stretch mix

Output
------
Creates augmented .npy files in data/processed/donate_a_cry/
and updates manifest.csv with synthetic samples marked.
"""

import os
import sys
import argparse
import random
from pathlib import Path
from collections import Counter
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG
from augment import augment_waveform


# Augmentation parameters
AUGMENT_CONFIG = {
    'pitch_shift_range': (-2, 2),      # semitones
    'time_stretch_range': (0.85, 1.15),
    'time_shift_max': 0.5,              # seconds
    'noise_snr_range': (15, 30),        # dB
    'mix_alpha_range': (0.3, 0.7),      # mixing ratio
    'volume_range': (0.8, 1.2),         # amplitude scaling
}


def load_audio(filepath, sr=CONFIG['sample_rate']):
    """Load audio file and return waveform."""
    if filepath.endswith('.npy'):
        y = np.load(filepath)
        # Ensure correct length
        target_len = int(CONFIG['clip_duration'] * sr)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode='constant')
        elif len(y) > target_len:
            y = y[:target_len]
        return y
    else:
        y, _ = librosa.load(filepath, sr=sr, mono=True, duration=CONFIG['clip_duration'])
        target_len = int(CONFIG['clip_duration'] * sr)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode='constant')
        return y


def pitch_shift(waveform, sr=CONFIG['sample_rate']):
    """Apply random pitch shifting."""
    n_steps = random.uniform(*AUGMENT_CONFIG['pitch_shift_range'])
    return librosa.effects.pitch_shift(waveform, sr=sr, n_steps=n_steps)


def time_stretch(waveform, sr=CONFIG['sample_rate']):
    """Apply random time stretching."""
    rate = random.uniform(*AUGMENT_CONFIG['time_stretch_range'])
    stretched = librosa.effects.time_stretch(waveform, rate=rate)
    
    # Pad or trim to original length
    target_len = len(waveform)
    if len(stretched) < target_len:
        stretched = np.pad(stretched, (0, target_len - len(stretched)), mode='constant')
    elif len(stretched) > target_len:
        stretched = stretched[:target_len]
    
    return stretched


def time_shift(waveform, sr=CONFIG['sample_rate']):
    """Apply random time shifting (circular)."""
    max_shift = int(AUGMENT_CONFIG['time_shift_max'] * sr)
    shift = random.randint(-max_shift, max_shift)
    return np.roll(waveform, shift)


def add_noise(waveform, sr=CONFIG['sample_rate']):
    """Add random Gaussian noise."""
    snr_db = random.uniform(*AUGMENT_CONFIG['noise_snr_range'])
    signal_power = np.mean(waveform ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(waveform))
    return waveform + noise


def mix_samples(waveform1, waveform2):
    """Mix two waveforms from the same class."""
    alpha = random.uniform(*AUGMENT_CONFIG['mix_alpha_range'])
    mixed = alpha * waveform1 + (1 - alpha) * waveform2
    # Normalize to prevent clipping
    max_val = np.max(np.abs(mixed))
    if max_val > 0:
        mixed = mixed / max_val * 0.9
    return mixed


def volume_change(waveform):
    """Apply random volume change."""
    gain = random.uniform(*AUGMENT_CONFIG['volume_range'])
    return waveform * gain


def dynamic_range_compression(waveform):
    """Apply simple dynamic range compression."""
    threshold = 0.3
    ratio = 4.0
    
    compressed = np.copy(waveform)
    mask = np.abs(compressed) > threshold
    
    # Compress peaks
    compressed[mask] = np.sign(compressed[mask]) * (
        threshold + (np.abs(compressed[mask]) - threshold) / ratio
    )
    
    return compressed


def apply_augmentation(waveform, aug_types=None, sr=CONFIG['sample_rate']):
    """Apply a random augmentation strategy."""
    if aug_types is None:
        aug_types = ['pitch', 'stretch', 'shift', 'noise', 'volume', 'compress']
    
    aug_type = random.choice(aug_types)
    
    if aug_type == 'pitch':
        return pitch_shift(waveform, sr)
    elif aug_type == 'stretch':
        return time_stretch(waveform, sr)
    elif aug_type == 'shift':
        return time_shift(waveform, sr)
    elif aug_type == 'noise':
        return add_noise(waveform, sr)
    elif aug_type == 'mix':
        # Return original - mixing requires second sample
        return waveform
    elif aug_type == 'volume':
        return volume_change(waveform)
    elif aug_type == 'compress':
        return dynamic_range_compression(waveform)
    else:
        return waveform


def balance_classes_with_augmentation(
    manifest_path,
    output_dir,
    target_count=None,
    multiplier=3,
    aug_types=None
):
    """Balance classes by augmenting minority classes."""
    import pandas as pd
    
    df = pd.read_csv(manifest_path)
    class_counts = df['label_name'].value_counts()
    
    if target_count is None:
        target_count = class_counts.max()
    
    print(f"Balancing classes to target: {target_count}")
    print(f"Current distribution:")
    for cls, count in class_counts.items():
        print(f"  {cls:12s}: {count:4d}")
    
    new_rows = []
    
    for class_name in class_counts.index:
        current_count = class_counts[class_name]
        
        if current_count >= target_count:
            continue
        
        needed = target_count - current_count
        class_df = df[df['label_name'] == class_name]
        
        print(f"\nGenerating {needed} samples for {class_name}...")
        
        generated = 0
        attempts = 0
        max_attempts = needed * 3
        
        while generated < needed and attempts < max_attempts:
            attempts += 1
            
            # Pick random source sample
            row = class_df.sample(1).iloc[0]
            
            try:
                waveform = load_audio(row['filepath'])
                
                # Apply augmentation
                if random.random() < 0.5:
                    aug_waveform = apply_augmentation(waveform, aug_types)
                else:
                    # Sometimes apply pipeline augment
                    aug_waveform = augment_waveform(
                        waveform, 
                        sr=CONFIG['sample_rate']
                    )
                
                # Generate unique filename
                base_name = Path(row['filepath']).stem
                aug_filename = f"{base_name}_aug{generated:04d}.npy"
                aug_path = Path(output_dir) / class_name / aug_filename
                aug_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Save
                np.save(aug_path, aug_waveform.astype(np.float32))
                
                # Add to manifest rows
                new_rows.append({
                    'filepath': str(aug_path),
                    'label': row['label'],
                    'label_name': class_name,
                    'synthetic': True
                })
                
                generated += 1
                
                if generated % 10 == 0:
                    print(f"  Generated {generated}/{needed}...")
                
            except Exception as e:
                print(f"  Error generating sample: {e}")
                continue
        
        print(f"  ✓ Generated {generated} samples for {class_name}")
    
    # Add synthetic column to original dataframe
    if 'synthetic' not in df.columns:
        df['synthetic'] = False
    
    # Combine
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([df, new_df], ignore_index=True)
    
    # Save updated manifest
    combined.to_csv(manifest_path, index=False)
    
    print(f"\n{'=' * 60}")
    print("Augmentation complete!")
    print(f"Original samples: {len(df)}")
    print(f"Synthetic samples: {len(new_df)}")
    print(f"Total: {len(combined)}")
    print(f"{'=' * 60}")
    
    return combined


def generate_mixed_samples(manifest_path, output_dir, mix_count=100):
    """Generate samples by mixing two cries from same class."""
    import pandas as pd
    
    df = pd.read_csv(manifest_path)
    
    print(f"Generating {mix_count} mixed samples...")
    
    new_rows = []
    class_names = df['label_name'].unique()
    
    for _ in range(mix_count):
        # Pick random class
        class_name = random.choice(class_names)
        class_df = df[df['label_name'] == class_name]
        
        if len(class_df) < 2:
            continue
        
        # Pick two random samples
        rows = class_df.sample(2)
        
        try:
            wave1 = load_audio(rows.iloc[0]['filepath'])
            wave2 = load_audio(rows.iloc[1]['filepath'])
            
            mixed = mix_samples(wave1, wave2)
            
            # Save
            aug_filename = f"mixed_{class_name}_{_:04d}.npy"
            aug_path = Path(output_dir) / class_name / aug_filename
            aug_path.parent.mkdir(parents=True, exist_ok=True)
            
            np.save(aug_path, mixed.astype(np.float32))
            
            new_rows.append({
                'filepath': str(aug_path),
                'label': rows.iloc[0]['label'],
                'label_name': class_name,
                'synthetic': True
            })
            
        except Exception as e:
            print(f"Error mixing: {e}")
            continue
    
    # Add to manifest
    if 'synthetic' not in df.columns:
        df['synthetic'] = False
    
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([df, new_df], ignore_index=True)
    combined.to_csv(manifest_path, index=False)
    
    print(f"✓ Generated {len(new_df)} mixed samples")
    return combined


def main():
    parser = argparse.ArgumentParser(description="Dataset Augmentation")
    parser.add_argument("--balance", action="store_true", help="Balance classes")
    parser.add_argument("--multiplier", type=int, default=3, help="Augmentation multiplier")
    parser.add_argument("--augment-types", nargs="+", 
                       choices=['pitch', 'stretch', 'shift', 'noise', 'mix', 'volume', 'compress'],
                       help="Augmentation types to use")
    parser.add_argument("--mix", type=int, help="Generate N mixed samples")
    parser.add_argument("--manifest", type=str, 
                       default="data/processed/donate_a_cry/manifest.csv",
                       help="Path to manifest CSV")
    parser.add_argument("--output-dir", type=str,
                       default="data/processed/donate_a_cry",
                       help="Output directory")
    
    args = parser.parse_args()
    
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    
    if not manifest_path.exists():
        print(f"ERROR: Manifest not found: {manifest_path}")
        print("Run preprocess.py first.")
        sys.exit(1)
    
    if args.balance:
        balance_classes_with_augmentation(
            manifest_path, 
            output_dir,
            multiplier=args.multiplier,
            aug_types=args.augment_types
        )
    
    if args.mix:
        generate_mixed_samples(manifest_path, output_dir, mix_count=args.mix)
    
    if not args.balance and not args.mix:
        print("No action specified. Use --balance or --mix")
        print()
        print("Examples:")
        print("  python scripts/augment_dataset.py --balance")
        print("  python scripts/augment_dataset.py --balance --multiplier 5")
        print("  python scripts/augment_dataset.py --mix 200")


if __name__ == "__main__":
    main()
