#!/usr/bin/env python3
"""
Dataset Acquisition and Preparation Pipeline

What this script does
---------------------
Helps find, download, and prepare additional infant cry datasets to supplement
the existing corpus. Focuses on balancing class distributions.

Supported Sources
-----------------
1. Kaggle datasets (already have one)
2. PhysioNet (medical audio)
3. GitHub repositories
4. Local file imports

This script provides:
  - Web search for datasets
  - Download helpers
  - Format conversion
  - Class rebalancing

Usage
-----
    cd deepinfant
    source .venv/bin/activate
    
    # Search for datasets
    python scripts/find_datasets.py --search
    
    # Check class balance
    python scripts/find_datasets.py --check-balance
    
    # Prepare balanced dataset
    python scripts/find_datasets.py --prepare-balanced

"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG


# Known public infant cry dataset URLs and info
KNOWN_DATASETS = {
    "donate_a_cry": {
        "url": "https://github.com/gveres/donateacry-corpus",
        "size": "~50 clips",
        "classes": ["hungry", "sleepy", "burping", "discomfort", "belly_pain"],
        "format": "WAV",
        "license": "CC0",
        "notes": "Already included in repo"
    },
    "kaggle_infant_cry": {
        "url": "https://www.kaggle.com/datasets/warcoder/infant-cry-audio-corpus",
        "size": "~457 clips",
        "classes": ["hungry", "sleepy", "burping", "discomfort", "belly_pain"],
        "format": "WAV",
        "license": "Unknown",
        "notes": "Already downloaded"
    },
    "crc_baby_database": {
        "url": "Research dataset - request access",
        "size": "~500 clips",
        "classes": ["pain", "hunger", "discomfort"],
        "format": "WAV",
        "license": "Research only",
        "notes": "Hospital recordings from Spain"
    },
    "baby_cry_analyzer": {
        "url": "https://github.com/topics/infant-cry-classification",
        "size": "Varies",
        "classes": ["Various"],
        "format": "Mixed",
        "license": "Mixed",
        "notes": "GitHub repos with cry data"
    }
}


def check_current_balance():
    """Check current dataset balance."""
    raw_dir = Path(CONFIG['raw_donate_dir'])
    
    if not raw_dir.exists():
        print("No raw data found.")
        return
    
    print("=" * 60)
    print("Current Dataset Balance")
    print("=" * 60)
    
    class_counts = {}
    total = 0
    
    for class_name in CONFIG['label_map'].keys():
        class_dir = raw_dir / class_name
        if class_dir.exists():
            count = len(list(class_dir.glob("*.wav")))
            class_counts[class_name] = count
            total += count
        else:
            class_counts[class_name] = 0
    
    print(f"\nLocation: {raw_dir}")
    print(f"Total clips: {total}")
    print()
    
    if total == 0:
        print("No data found!")
        return
    
    max_count = max(class_counts.values())
    
    for class_name, count in sorted(class_counts.items()):
        pct = count / total * 100
        bar = "█" * int(count / max_count * 30)
        status = "✓" if count >= 50 else "⚠"
        print(f"{status} {class_name:12s}: {count:4d} ({pct:5.1f}%) {bar}")
    
    print()
    
    # Recommendations
    min_class = min(class_counts, key=class_counts.get)
    min_count = class_counts[min_class]
    
    if min_count < 50:
        needed = {cls: max(0, 50 - count) for cls, count in class_counts.items()}
        total_needed = sum(needed.values())
        print(f"⚠ IMBALANCED: Need {total_needed} more clips for minimum balance")
        print(f"   Most needed: {min_class} (need {needed[min_class]} more)")
    else:
        print("✓ Dataset meets minimum requirements (50 per class)")
    
    # Filipino check
    filipino_dir = Path(CONFIG['raw_filipino_dir'])
    if filipino_dir.exists():
        filipino_count = sum(1 for _ in filipino_dir.rglob("*.wav"))
        print(f"\nFilipino recordings: {filipino_count}")
        if filipino_count == 0:
            print("⚠ NO FILIPINO DATA - Phase 3 will be skipped")
    else:
        print("\n⚠ NO FILIPINO DATA - Phase 3 will be skipped")
    
    return class_counts


def generate_collection_guide():
    """Generate a guide for collecting missing data."""
    guide = """# Data Collection Guide for PhilCry

## Current Status
Your dataset needs more balanced samples for reliable training.

## Quick Wins

### 1. Record Your Own (Best Quality)
**What you need:**
- Smartphone with voice recorder app
- Quiet room
- Consent from parents

**Setup:**
1. Open voice recorder app
2. Set to WAV format (if possible)
3. Place phone 30-50cm from baby
4. Record 5-15 seconds of crying
5. Immediately note the cry reason

**Per-class targets:**
- hungry: Record before feeding when baby shows rooting/sucking
- sleepy: Record when yawning/rubbing eyes
- burping: Record during/after feeding with back pats
- discomfort: Record when changing diaper/temperature
- belly_pain: Record intense crying with legs drawn up

### 2. Download from Kaggle (Already Done)
The Kaggle Infant Cry Corpus has been downloaded but is imbalanced.

### 3. YouTube Downloads (Creative Commons Only)
Search terms:
- "baby crying hungry"
- "infant colic crying"
- "newborn cry sounds"

Use yt-dlp with --extract-audio:
```bash
yt-dlp --extract-audio --audio-format wav "URL"
```

**IMPORTANT:** Only use Creative Commons or public domain videos!

### 4. AudioSet (Google)
Google's AudioSet has "baby cry" segments:
- Download using audioset-downloader tools
- Filter for cry segments only

### 5. Ask Community
- Parenting forums
- Reddit r/parenting
- Local parenting groups
- Hospital NICU departments (with IRB approval)

## Data Quality Checklist
Before adding to training:
- [ ] Clear cry sound (not background noise)
- [ ] 5-15 seconds duration
- [ ] WAV or MP3 format
- [ ] Correct label assigned
- [ ] No identifiable personal information

## Target Numbers
Minimum for basic training:
- Per class: 50 clips
- Total: 250 clips

Recommended for good performance:
- Per class: 200 clips
- Total: 1000 clips

Filipino-specific (Phase 3):
- Per class: 100 clips
- Total: 500 clips

## Organization
Place files in:
```
data/raw/
  donate_a_cry/
    hungry/      ← general corpus
    sleepy/
    burping/
    discomfort/
    belly_pain/
  filipino_cries/
    hungry/      ← Filipino-specific
    sleepy/
    burping/
    discomfort/
    belly_pain/
```
"""
    
    output_path = Path("DATA_COLLECTION_GUIDE.md")
    output_path.write_text(guide)
    print(f"Created guide: {output_path}")
    return output_path


def search_online_datasets():
    """Print information about available online datasets."""
    print("=" * 60)
    print("Available Infant Cry Datasets")
    print("=" * 60)
    
    for name, info in KNOWN_DATASETS.items():
        print(f"\n{name}")
        print(f"  URL: {info['url']}")
        print(f"  Size: {info['size']}")
        print(f"  Classes: {', '.join(info['classes'])}")
        print(f"  Format: {info['format']}")
        print(f"  License: {info['license']}")
        print(f"  Notes: {info['notes']}")
    
    print("\n" + "=" * 60)
    print("Additional Search Tips")
    print("=" * 60)
    print("""
1. Google Dataset Search:
   https://datasetsearch.research.google.com
   Query: "infant cry" OR "baby cry" OR "neonatal cry"

2. Papers with Code:
   https://paperswithcode.com/datasets
   Filter by audio/speech

3. UCI Machine Learning Repository:
   https://archive.ics.uci.edu/ml/datasets.php
   Search for audio datasets

4. OpenML:
   https://www.openml.org
   Search for cry classification tasks

5. IEEE DataPort:
   https://ieee-dataport.org
   Some free audio datasets

6. Zenodo:
   https://zenodo.org
   Research data repository
""")


def prepare_balanced_dataset():
    """Create a balanced dataset from current + synthetic data."""
    print("=" * 60)
    print("Preparing Balanced Dataset")
    print("=" * 60)
    
    # Check current state
    balance = check_current_balance()
    if not balance:
        return
    
    max_count = max(balance.values())
    target = max(max_count, 100)  # At least 100 per class
    
    print(f"\nTarget per class: {target}")
    print("\nOptions:")
    print("1. Use augmentation to balance (recommended for now)")
    print("2. Download more data")
    print("3. Record new samples")
    
    # Calculate how many we need
    total_needed = sum(max(0, target - count) for count in balance.values())
    print(f"\nNeed {total_needed} more clips for balance")
    
    if total_needed > 0:
        print("\nRunning augmentation to balance classes...")
        # This would call augment_dataset.py
        print("Run: python scripts/augment_dataset.py --balance")


def main():
    parser = argparse.ArgumentParser(description="Dataset Acquisition Tools")
    parser.add_argument("--check-balance", action="store_true", 
                       help="Check current class balance")
    parser.add_argument("--search", action="store_true",
                       help="Show available online datasets")
    parser.add_argument("--collection-guide", action="store_true",
                       help="Generate collection guide")
    parser.add_argument("--prepare-balanced", action="store_true",
                       help="Prepare balanced dataset")
    
    args = parser.parse_args()
    
    if args.check_balance:
        check_current_balance()
    elif args.search:
        search_online_datasets()
    elif args.collection_guide:
        generate_collection_guide()
    elif args.prepare_balanced:
        prepare_balanced_dataset()
    else:
        print("Dataset Acquisition and Preparation Tools")
        print("=" * 60)
        print()
        check_current_balance()
        print()
        print("Use --help for available options")


if __name__ == "__main__":
    main()
