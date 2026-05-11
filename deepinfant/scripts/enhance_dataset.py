#!/usr/bin/env python3
"""
PhilCry Data Enhancement Pipeline

What this script does
---------------------
Master script that orchestrates all data improvement strategies:
1. Checks current dataset state
2. Augments minority classes to balance distribution
3. Generates synthetic mixed samples
4. Re-runs preprocessing and training
5. Evaluates results

Usage
-----
    cd deepinfant
    source .venv/bin/activate
    python scripts/enhance_dataset.py

This will:
  - Balance classes using augmentation (target: 100 per class)
  - Generate 200 mixed samples
  - Re-preprocess all data
  - Retrain from scratch
  - Evaluate new model
"""

import os
import sys
import subprocess
from pathlib import Path
from collections import Counter

# Add cnn14 to path
sys.path.insert(0, str(Path(__file__).parent.parent / "cnn14"))
from config import CONFIG


def run_command(cmd, description, cwd=None):
    """Run a shell command and report results."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    
    if cwd is None:
        cwd = Path(__file__).parent.parent
    
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=False,
        text=True,
        cwd=cwd
    )
    
    if result.returncode != 0:
        print(f"WARNING: Command failed with code {result.returncode}")
        return False
    
    return True


def check_data_status():
    """Check current data status."""
    print("=" * 60)
    print("Current Data Status")
    print("=" * 60)
    
    raw_dir = Path(CONFIG['raw_donate_dir'])
    filipino_dir = Path(CONFIG['raw_filipino_dir'])
    
    # Count donate data
    donate_counts = {}
    total_donate = 0
    
    if raw_dir.exists():
        for class_name in CONFIG['label_map'].keys():
            class_dir = raw_dir / class_name
            count = len(list(class_dir.glob("*.wav"))) if class_dir.exists() else 0
            donate_counts[class_name] = count
            total_donate += count
    
    print(f"\nDonate-a-Cry corpus: {total_donate} clips")
    for cls, count in sorted(donate_counts.items()):
        print(f"  {cls:12s}: {count:4d}")
    
    # Count Filipino data
    filipino_count = 0
    if filipino_dir.exists():
        filipino_count = sum(1 for _ in filipino_dir.rglob("*.wav"))
    
    print(f"\nFilipino corpus: {filipino_count} clips")
    if filipino_count == 0:
        print("  ⚠ WARNING: No Filipino data - Phase 3 will be skipped")
    
    return donate_counts, filipino_count


def augment_and_balance():
    """Run augmentation to balance classes."""
    print("\n" + "=" * 60)
    print("Step 1: Balancing Classes with Augmentation")
    print("=" * 60)
    
    # Run augmentation script
    cmd = f"{sys.executable} scripts/augment_dataset.py --balance --multiplier 5"
    success = run_command(cmd, "Augmenting minority classes")
    
    if not success:
        print("⚠ Augmentation failed, trying fallback...")
        return False
    
    return True


def generate_mixed_samples():
    """Generate mixed samples."""
    print("\n" + "=" * 60)
    print("Step 2: Generating Mixed Samples")
    print("=" * 60)
    
    cmd = f"{sys.executable} scripts/augment_dataset.py --mix 200"
    success = run_command(cmd, "Generating mixed samples")
    
    return success


def retrain_model():
    """Run the full training pipeline."""
    print("\n" + "=" * 60)
    print("Step 3: Retraining Model")
    print("=" * 60)
    
    # Run full pipeline
    cmd = f"{sys.executable} run_pipeline.py"
    success = run_command(cmd, "Running full training pipeline")
    
    return success


def setup_filipino_collection():
    """Set up Filipino data collection."""
    print("\n" + "=" * 60)
    print("Filipino Data Collection Setup")
    print("=" * 60)
    
    # Create template
    cmd = f"{sys.executable} scripts/collect_filipino_data.py --create-template"
    run_command(cmd, "Creating collection template")
    
    print("\n" + "=" * 60)
    print("To collect Filipino data:")
    print("=" * 60)
    print("""
1. Share the recording template: data/raw/filipino_cries/RECORDING_LOG.md

2. Ask Filipino parents/caregivers to record:
   - 5-15 second clips
   - One of 5 cry types
   - In quiet environment
   - Using smartphone voice recorder

3. Collect via:
   - Google Forms + Google Drive
   - Direct file sharing
   - Hospital partnerships

4. Import collected data:
   python scripts/collect_filipino_data.py --import-from /path/to/recordings --label hungry
""")


def print_summary():
    """Print final summary."""
    print("\n" + "=" * 60)
    print("Enhancement Complete!")
    print("=" * 60)
    print("""
Next Steps:
1. Check evaluation results above
2. If performance is still low, consider:
   - Recording more real data (especially minority classes)
   - Collecting Filipino-specific recordings
   - Trying different model architectures

3. To continue improving:
   - Add more diverse recordings
   - Experiment with hyperparameters in config.py
   - Try different augmentation strategies

4. For deployment:
   - Export model: python cnn14/export.py
   - Copy to Raspberry Pi: rpi5/ directory
""")


def main():
    print("=" * 60)
    print("PhilCry Dataset Enhancement Pipeline")
    print("=" * 60)
    
    # Check current status
    donate_counts, filipino_count = check_data_status()
    
    # Ask what to do
    print("\n" + "=" * 60)
    print("Available Actions")
    print("=" * 60)
    print("""
1. Balance dataset with augmentation (recommended now)
2. Set up Filipino data collection
3. Run full enhancement pipeline
4. Exit
""")
    
    choice = input("Choose action (1-4) [3]: ").strip() or "3"
    
    if choice == "1":
        augment_and_balance()
        retrain_model()
    elif choice == "2":
        setup_filipino_collection()
    elif choice == "3":
        # Full pipeline
        print("\nRunning full enhancement pipeline...")
        print("This will take 10-30 minutes depending on your GPU.")
        print()
        
        confirm = input("Continue? (y/n) [y]: ").strip().lower() or "y"
        if confirm == "y":
            augment_and_balance()
            generate_mixed_samples()
            retrain_model()
            print_summary()
    else:
        print("Exiting.")
        return


if __name__ == "__main__":
    main()
