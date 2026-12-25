# Day 9 Notes - Data Preprocessing Pipeline

**Date:** 26 December 2026  
**Author:** Shubham Malik

## 🎯 What was accomplished today

1. **Created Preprocessing Pipeline (`src/preprocess.py`)**
   - Load raw data
   - Handle missing values (interpolation)
   - Remove outliers (z-score, threshold=3.0)
   - Normalize coordinates and physics variables
   - Train/Val/Test split (70/15/15)
   - Save processed data

2. **Created PyTorch Dataset Class (`src/dataset.py`)**
   - PINNDataset class
   - Returns dict with x, y, t, u, v, p
   - Compatible with DataLoader

## 📊 Pipeline Steps

| Step | Operation | Output |
|------|-----------|--------|
| 1 | Load data | Raw DataFrame |
| 2 | Missing values | Clean DataFrame |
| 3 | Outlier removal | Outlier-free data |
| 4 | Normalization | Scaled data |
| 5 | Train/Val/Test split | 3 datasets |
| 6 | Save | CSV files |

## 🚀 Next Steps

1. Run preprocessing pipeline
2. Use PyTorch DataLoader for batching
3. Hyperparameter tuning