#!/usr/bin/env python3
"""
Download and organize the Infant Cry Audio Corpus from Kaggle.

What this script does
---------------------
1. Checks for Kaggle API credentials
2. Downloads the dataset: https://www.kaggle.com/datasets/warcoder/infant-cry-audio-corpus
3. Organizes WAV files into class folders matching CONFIG['label_map']
4. Places them under data/raw/ for preprocessing

Prerequisites
-------------
- Kaggle account (free)
- Kaggle API token: ~/.kaggle/kaggle.json
  Get it from: https://www.kaggle.com/settings/account → "Create New Token"
- Install kaggle package: pip install kaggle

Usage
-----
    cd deepinfant
    source .venv/bin/activate
    python scripts/download_kaggle_corpus.py

The script will:
  - Download to data/raw/kaggle_download/
  - Organize to data/raw/kaggle_cries/<class_name>/
  - Run preprocess.py on the new data
  - Update dataset splits
"""

import os
import sys
import shutil
import zipfile
import subprocess
from pathlib import Path
from collections import Counter

# Add parent to path so we can import config
_SCRIPT_DIR = Path(__file__).parent.resolve()
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "cnn14"))

from config import CONFIG


# ── Configuration ────────────────────────────────────────────────────────

KAGGLE_DATASET = "warcoder/infant-cry-audio-corpus"
DOWNLOAD_DIR = _PROJECT_ROOT / "data" / "raw" / "kaggle_download"
OUTPUT_DIR = _PROJECT_ROOT / "data" / "raw" / "kaggle_cries"

# Map Kaggle folder/file patterns to our class names
# The Kaggle dataset uses: hungry, sleepy, burping, discomfort, belly_pain
CLASS_MAP = {
    "hungry": "hungry",
    "sleepy": "sleepy",
    "burping": "burping",
    "discomfort": "discomfort",
    "belly_pain": "belly_pain",
    "bellypain": "belly_pain",
    "tired": "sleepy",
}


def check_kaggle_auth():
    """Verify Kaggle API is configured (supports both old kaggle.json and new access_token)."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    access_token = kaggle_dir / "access_token"
    
    # Check if either auth method exists
    if not kaggle_json.exists() and not access_token.exists():
        print("ERROR: Kaggle API token not found!")
        print(f"  Expected one of:")
        print(f"    - {kaggle_json} (legacy)")
        print(f"    - {access_token} (new access token)")
        print()
        print("To fix:")
        print("  1. Go to https://www.kaggle.com/settings/account")
        print('  2. Click "Create New Token"')
        print("  3. Save the token to ~/.kaggle/access_token")
        print("     OR save kaggle.json to ~/.kaggle/kaggle.json")
        print("  4. Run: chmod 600 ~/.kaggle/access_token")
        sys.exit(1)
    
    # Set proper permissions (Kaggle requires 600)
    for auth_file in [kaggle_json, access_token]:
        if auth_file.exists():
            os.chmod(auth_file, 0o600)
    
    print(f"Kaggle auth found: {access_token if access_token.exists() else kaggle_json}")
    
    # Check kaggle command works
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "list", "-s", "infant-cry"],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            print("WARNING: kaggle command failed. Trying to install...")
            subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "kaggle"], check=True)
    except FileNotFoundError:
        print("Installing kaggle package...")
        subprocess.run([sys.executable, "-m", "pip", "install", "kaggle"], check=True)
    except subprocess.TimeoutExpired:
        print("WARNING: kaggle command timed out. Proceeding anyway...")


def download_dataset():
    """Download the Kaggle dataset as a ZIP."""
    print(f"Downloading dataset: {KAGGLE_DATASET}")
    print(f"Download directory: {DOWNLOAD_DIR}")
    
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check if already downloaded
    zip_files = list(DOWNLOAD_DIR.glob("*.zip"))
    if zip_files:
        print(f"Found existing ZIP: {zip_files[0]}")
        return zip_files[0]
    
    # Download
    cmd = [
        "kaggle", "datasets", "download",
        "-d", KAGGLE_DATASET,
        "-p", str(DOWNLOAD_DIR),
        "--unzip"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"ERROR: Download failed!")
        print(f"stdout: {result.stdout}")
        print(f"stderr: {result.stderr}")
        sys.exit(1)
    
    print("Download complete!")
    
    # Find the ZIP or extracted contents
    zip_files = list(DOWNLOAD_DIR.glob("*.zip"))
    if zip_files:
        return zip_files[0]
    return None


def find_wav_files(directory: Path):
    """Recursively find all WAV files in directory."""
    wav_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith('.wav'):
                wav_files.append(Path(root) / f)
    return wav_files


def guess_class_from_path(filepath: Path) -> str | None:
    """Guess class from file path using folder names or filename."""
    path_str = str(filepath).lower()
    
    # Check folder names first
    parts = filepath.parts
    for part in parts:
        part_clean = part.lower().replace(" ", "").replace("-", "").replace("_", "")
        for key, class_name in CLASS_MAP.items():
            if key in part_clean or part_clean.startswith(key):
                return class_name
    
    # Check filename
    filename = filepath.stem.lower()
    for key, class_name in CLASS_MAP.items():
        if key in filename:
            return class_name
    
    return None


def organize_files(source_dir: Path, output_dir: Path):
    """Organize WAV files into class folders."""
    print(f"\nOrganizing files from {source_dir} to {output_dir}")
    
    wav_files = find_wav_files(source_dir)
    print(f"Found {len(wav_files)} WAV files")
    
    if not wav_files:
        print("ERROR: No WAV files found!")
        return Counter()
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    for class_name in CONFIG['label_map'].keys():
        (output_dir / class_name).mkdir(exist_ok=True)
    
    # Copy files to appropriate folders
    counts = Counter()
    skipped = []
    
    for wav_file in wav_files:
        class_name = guess_class_from_path(wav_file)
        
        if class_name is None:
            skipped.append(wav_file)
            continue
        
        # Generate unique filename to avoid collisions
        dest = output_dir / class_name / wav_file.name
        counter = 1
        while dest.exists():
            stem = wav_file.stem
            dest = output_dir / class_name / f"{stem}_{counter}{wav_file.suffix}"
            counter += 1
        
        shutil.copy2(wav_file, dest)
        counts[class_name] += 1
    
    print(f"\nOrganized {sum(counts.values())} files:")
    for class_name, count in sorted(counts.items()):
        print(f"  {class_name:12s}: {count:4d} files")
    
    if skipped:
        print(f"\nSkipped {len(skipped)} unclassifiable files:")
        for f in skipped[:10]:
            print(f"  - {f}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
    
    return counts


def run_preprocess():
    """Run preprocess.py on the organized data."""
    print("\n" + "="*60)
    print("Running preprocess.py on Kaggle data...")
    print("="*60)
    
    preprocess_script = _PROJECT_ROOT / "cnn14" / "preprocess.py"
    
    # We need to run preprocess with the kaggle_cries dir
    # preprocess.py expects to be run from cnn14/ or imported
    cmd = [
        sys.executable, str(preprocess_script),
        "--raw-dir", str(OUTPUT_DIR),
        "--out-dir", str(_PROJECT_ROOT / "data" / "processed" / "kaggle_cries")
    ]
    
    # Check if preprocess.py supports CLI args
    result = subprocess.run(
        [sys.executable, str(preprocess_script), "--help"],
        capture_output=True, text=True
    )
    
    if result.returncode == 0 and "--raw-dir" in result.stdout:
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=_PROJECT_ROOT / "cnn14")
    else:
        print("Note: preprocess.py doesn't support --raw-dir flag.")
        print("Please manually run from cnn14/ directory after organizing.")
        print(f"  cd cnn14 && python preprocess.py")
        print(f"  (Edit the raw_dir in preprocess.py to point to {OUTPUT_DIR})")


def print_next_steps():
    """Print instructions for next steps."""
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print(f"""
1. Kaggle data is organized at:
   {OUTPUT_DIR}

2. To preprocess and include in training, you have options:

   OPTION A - Merge with existing donate_a_cry data:
     cp -r {OUTPUT_DIR}/* {CONFIG['raw_donate_dir']}/
     cd {_PROJECT_ROOT}
     source .venv/bin/activate
     python run_pipeline.py

   OPTION B - Keep as separate corpus:
     Edit cnn14/config.py to add the new data path
     Or copy files to filipino_cries/ if they are Filipino recordings

3. To verify the data:
   ls -R {OUTPUT_DIR}

4. To start training with the expanded dataset:
   cd {_PROJECT_ROOT}
   source .venv/bin/activate
   python run_pipeline.py
""")


def main():
    print("="*60)
    print("Infant Cry Audio Corpus - Kaggle Downloader")
    print("="*60)
    
    # Step 1: Check auth
    check_kaggle_auth()
    
    # Step 2: Download
    zip_file = download_dataset()
    
    # Step 3: Check what's in the download dir
    print(f"\nDownload directory contents:")
    for item in sorted(DOWNLOAD_DIR.iterdir()):
        print(f"  {item.name}")
    
    # Step 4: Organize
    counts = organize_files(DOWNLOAD_DIR, OUTPUT_DIR)
    
    if sum(counts.values()) == 0:
        print("\nERROR: No files were organized. Check the download.")
        sys.exit(1)
    
    # Step 5: Print next steps
    print_next_steps()
    
    print("\nDone!")


if __name__ == "__main__":
    main()
