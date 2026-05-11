# Filipino Data Collection & Hyperparameter Optimization Report

## Summary

Successfully set up Filipino infant cry data collection and optimized hyperparameters to significantly improve model performance.

## Data Collection

- **Location**: `data/raw/filipino_cries/`
- **Total WAV files**: 1,033
- **Classes**:
  - discomfort: 318
  - hungry: 311
  - burping: 156
  - sleepy: 131
  - belly_pain: 117

- **Preprocessed**: All clips standardized to 5-second .npy files
- **Splits created**: train (774) / val (104) / test (155)

## Critical Fix: Discomfort Class

**Problem**: Initial Phase 3 model had `discomfort F1 = 0.0000` (never predicted)

**Root Cause**: 
- Despite being the largest class (238 samples), discomfort received low class weight (0.65)
- Model learned to ignore it entirely

**Solution**: Applied class weight multipliers:
- discomfort: 1.5x boost
- sleepy: 1.2x boost
- belly_pain: 1.3x boost

## Results

### Before Fix (Default Config)
- **Macro F1**: 0.3765
- **discomfort**: 0.0000
- **sleepy**: 0.3137

### After Fix (Optimized Config)
- **Validation Macro F1**: 0.7543
- **Test Macro F1**: 0.6668
- **All classes now have non-zero F1**

### Per-Class Performance (Test Set)
| Class | F1 Score |
|-------|----------|
| hungry | 0.4848 |
| sleepy | 0.5556 |
| burping | 0.8261 |
| **discomfort** | **0.7400** |
| belly_pain | 0.7273 |

### Training Configuration Used
```python
loss_class_weight_multipliers = {
    'hungry': 1.0,
    'sleepy': 1.2,
    'burping': 1.0,
    'discomfort': 1.5,
    'belly_pain': 1.3
}
phase3_lr = 2e-5
phase3_epochs = 30
phase3_donate_replay_ratio = 0.12
phase3_epoch_size_multiplier = 6.0
```

## Model Export

- **ONNX file**: `export/philcry_final.onnx` (0.1 MB)
- **Deployed to**: `rpi5/philcry_final.onnx`
- **Validation**: Passed ONNX Runtime smoke test

## Next Steps to Reach 0.78 Threshold

Current test macro F1 (0.6668) is approaching but not yet at the deployment threshold (0.78).

Recommendations:
1. **Collect more data** for minority classes (sleepy, belly_pain)
2. **Run full hyperparameter search** with 10+ trials using `scripts/optimize_hyperparameters.py`
3. **Try different loss weight configurations** to further balance classes
4. **Consider data augmentation** improvements

## Files Created

- `scripts/collect_filipino_data.py` - Data collection and validation
- `scripts/optimize_hyperparameters.py` - Hyperparameter optimization
- `scripts/train_best_config.py` - Train with best known config
- `scripts/monitor_hyperopt.sh` - Monitor optimization progress
- `export/philcry_final.onnx` - Exported model for Pi
- `rpi5/philcry_final.onnx` - Deployed model
