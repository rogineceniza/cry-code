#!/usr/bin/env python3
"""
Filipino Infant Cry Data Collection System

What this script does
---------------------
Provides tools to collect, validate, and organize Filipino infant cry recordings.
Can work with:
  - Manual recordings from parents/caregivers
  - Batch imports from existing collections
  - Web scraping (with proper permissions)

Usage
-----
    cd deepinfant
    source .venv/bin/activate
    
    # Interactive mode - guides you through collection
    python scripts/collect_filipino_data.py --interactive
    
    # Validate existing recordings
    python scripts/collect_filipino_data.py --validate data/raw/filipino_cries
    
    # Import from a folder of WAV files
    python scripts/collect_filipino_data.py --import-from /path/to/recordings --label hungry

Directory Structure
-------------------
data/raw/filipino_cries/
  hungry/
    recording_001.wav
    recording_002.wav
  sleepy/
  burping/
  discomfort/
  belly_pain/
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG


def get_expected_classes():
    """Return list of valid class names from config."""
    return list(CONFIG['label_map'].keys())


def validate_audio_file(filepath, min_duration=1.0, max_duration=30.0):
    """Check if audio file is valid and suitable for training."""
    try:
        y, sr = librosa.load(filepath, sr=CONFIG['sample_rate'], mono=True)
        duration = len(y) / sr
        
        issues = []
        if duration < min_duration:
            issues.append(f"Too short ({duration:.1f}s < {min_duration}s)")
        if duration > max_duration:
            issues.append(f"Too long ({duration:.1f}s > {max_duration}s)")
        
        # Check for silence
        rms = np.sqrt(np.mean(y**2))
        if rms < 0.001:
            issues.append("Nearly silent")
        
        # Check for clipping
        if np.max(np.abs(y)) > 0.99:
            issues.append("Possible clipping detected")
        
        return {
            'valid': len(issues) == 0,
            'duration': duration,
            'rms': rms,
            'issues': issues,
            'sample_rate': sr
        }
    except Exception as e:
        return {
            'valid': False,
            'duration': 0,
            'rms': 0,
            'issues': [f"Error loading: {str(e)}"],
            'sample_rate': 0
        }


def setup_directories(base_dir):
    """Create class subdirectories for Filipino data."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    
    for class_name in get_expected_classes():
        (base / class_name).mkdir(exist_ok=True)
        print(f"  ✓ {base / class_name}")
    
    return base


def interactive_collection():
    """Guide user through collecting Filipino cry recordings."""
    print("=" * 60)
    print("Filipino Infant Cry Data Collection")
    print("=" * 60)
    print()
    print("This tool helps you organize Filipino infant cry recordings.")
    print("You'll need WAV files organized by cry type.")
    print()
    
    base_dir = input(f"Where to save Filipino data? [default: data/raw/filipino_cries]: ").strip()
    if not base_dir:
        base_dir = "data/raw/filipino_cries"
    
    base_path = Path(base_dir)
    print(f"\nSetting up directories in {base_path}...")
    setup_directories(base_path)
    
    print("\n" + "=" * 60)
    print("Recording Guidelines")
    print("=" * 60)
    print("""
For each recording:
  1. Use a smartphone or audio recorder
  2. Record in a quiet room (minimize background noise)
  3. Place microphone 30-50cm from the baby
  4. Record 5-15 seconds of crying
  5. Note the reason for crying (label)
  
Recommended minimum per class:
  - hungry:     50 recordings
  - sleepy:     50 recordings  
  - burping:    50 recordings
  - discomfort: 50 recordings
  - belly_pain: 50 recordings
""")
    
    print("\n" + "=" * 60)
    print("Validating existing files...")
    print("=" * 60)
    
    total_valid = 0
    total_invalid = 0
    
    for class_name in get_expected_classes():
        class_dir = base_path / class_name
        if not class_dir.exists():
            continue
        
        wav_files = list(class_dir.glob("*.wav"))
        if not wav_files:
            continue
        
        print(f"\n{class_name}: {len(wav_files)} files")
        valid_count = 0
        
        for wav_file in wav_files:
            result = validate_audio_file(wav_file)
            if result['valid']:
                valid_count += 1
            else:
                print(f"  ⚠ {wav_file.name}: {', '.join(result['issues'])}")
        
        total_valid += valid_count
        total_invalid += len(wav_files) - valid_count
        print(f"  ✓ Valid: {valid_count}/{len(wav_files)}")
    
    print(f"\n{'=' * 60}")
    print(f"Summary: {total_valid} valid, {total_invalid} invalid")
    print(f"{'=' * 60}")


def validate_directory(directory):
    """Validate all audio files in a directory."""
    base_path = Path(directory)
    
    if not base_path.exists():
        print(f"ERROR: Directory not found: {base_path}")
        return
    
    print(f"Validating: {base_path}")
    print("=" * 60)
    
    class_counts = Counter()
    issues_found = []
    
    for class_name in get_expected_classes():
        class_dir = base_path / class_name
        if not class_dir.exists():
            print(f"\n⚠ Missing directory: {class_dir}")
            continue
        
        wav_files = list(class_dir.glob("*.wav"))
        class_counts[class_name] = len(wav_files)
        
        if not wav_files:
            print(f"\n{class_name}: No files")
            continue
        
        valid_count = 0
        class_issues = []
        
        for wav_file in wav_files:
            result = validate_audio_file(wav_file)
            if result['valid']:
                valid_count += 1
            else:
                class_issues.append(f"  {wav_file.name}: {', '.join(result['issues'])}")
        
        print(f"\n{class_name}: {valid_count}/{len(wav_files)} valid")
        if class_issues:
            for issue in class_issues[:5]:  # Show first 5
                print(issue)
            if len(class_issues) > 5:
                print(f"  ... and {len(class_issues) - 5} more issues")
        
        issues_found.extend(class_issues)
    
    print("\n" + "=" * 60)
    print("Class Distribution:")
    total = sum(class_counts.values())
    for class_name, count in class_counts.most_common():
        pct = count / total * 100 if total > 0 else 0
        print(f"  {class_name:12s}: {count:4d} ({pct:5.1f}%)")
    print(f"  {'Total':12s}: {total:4d}")
    
    if total < 250:
        print(f"\n⚠ LOW DATA WARNING: Need at least 50 per class (250 total)")
        print(f"   Currently have {total} files")
    
    return class_counts


def import_from_directory(source_dir, label, target_dir="data/raw/filipino_cries"):
    """Import WAV files from a source directory into the Filipino corpus."""
    source = Path(source_dir)
    target = Path(target_dir) / label
    
    if not source.exists():
        print(f"ERROR: Source directory not found: {source}")
        return
    
    if label not in get_expected_classes():
        print(f"ERROR: Invalid label '{label}'")
        print(f"Valid labels: {', '.join(get_expected_classes())}")
        return
    
    target.mkdir(parents=True, exist_ok=True)
    
    wav_files = list(source.glob("*.wav"))
    if not wav_files:
        print(f"No WAV files found in {source}")
        return
    
    print(f"Importing {len(wav_files)} files to {target}")
    
    imported = 0
    skipped = 0
    
    for wav_file in wav_files:
        # Validate before importing
        result = validate_audio_file(wav_file)
        
        if not result['valid']:
            print(f"  ⚠ Skipping {wav_file.name}: {', '.join(result['issues'])}")
            skipped += 1
            continue
        
        # Generate unique filename
        dest = target / wav_file.name
        counter = 1
        while dest.exists():
            dest = target / f"{wav_file.stem}_{counter}{wav_file.suffix}"
            counter += 1
        
        shutil.copy2(wav_file, dest)
        imported += 1
    
    print(f"\n✓ Imported: {imported}")
    print(f"⚠ Skipped: {skipped}")
    print(f"Total in {label}: {len(list(target.glob('*.wav')))}")


def create_collection_template():
    """Create a recording log template for caregivers."""
    template = """# Filipino Infant Cry Recording Log

## Instructions
1. Record 5-15 seconds of crying for each event
2. Use WAV format if possible (or convert later)
3. Note the apparent cause of crying
4. Record in a quiet environment

## Recording Log

| Date | Time | Baby Age | Cry Type | Filename | Notes |
|------|------|----------|----------|----------|-------|
|      |      |          | hungry   |          |       |
|      |      |          | sleepy   |          |       |
|      |      |          | burping  |          |       |
|      |      |          | discomfort |        |       |
|      |      |          | belly_pain |        |       |

## Cry Type Descriptions
- **hungry**: Rhythmic crying, sucking motions, rooting
- **sleepy**: Whining, rubbing eyes, yawning
- **burping**: Short cries during/after feeding, squirming
- **discomfort**: Fussy, temperature/clothing issues
- **belly_pain**: High-pitched, legs drawn up, intense

## Minimum Targets
- Each class: 50 recordings minimum
- Total goal: 250+ recordings
- Duration per clip: 5-15 seconds
"""
    
    output_file = Path("data/raw/filipino_cries/RECORDING_LOG.md")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(template)
    print(f"Created recording template: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Filipino Infant Cry Data Collection")
    parser.add_argument("--interactive", action="store_true", help="Interactive collection mode")
    parser.add_argument("--validate", type=str, help="Validate directory")
    parser.add_argument("--import-from", type=str, help="Import from directory")
    parser.add_argument("--label", type=str, help="Label for imported files")
    parser.add_argument("--create-template", action="store_true", help="Create recording template")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_collection()
    elif args.validate:
        validate_directory(args.validate)
    elif args.import_from:
        if not args.label:
            print("ERROR: --label required when using --import-from")
            sys.exit(1)
        import_from_directory(args.import_from, args.label)
    elif args.create_template:
        create_collection_template()
    else:
        print("Filipino Infant Cry Data Collection")
        print("=" * 60)
        print()
        print("No action specified. Use one of:")
        print("  --interactive          Guided data collection")
        print("  --validate DIR         Validate existing recordings")
        print("  --import-from DIR      Import existing WAV files")
        print("  --label CLASS          Label for imported files")
        print("  --create-template      Create recording log template")
        print()
        print("Example:")
        print("  python scripts/collect_filipino_data.py --interactive")


if __name__ == "__main__":
    main()
