# The Phoenix Protocol: Comprehensive Implementation Guide

**Date:** January 06, 2026
**Project:** Lightweight Neuro-Oncology AI Optimization
**Architecture:** NeuroSnake (Dynamic Snake Convolutions + MobileViT-v2 + Coordinate/SEVector Attention)
**Version:** 2.0 (Verified SOTA)

---

## Executive Summary

The Phoenix Protocol represents a complete reimagining of lightweight brain tumor detection AI.
**Status**: Production-Ready.
**Key Features**:
- **NeuroSnake Architecture**: Deformable convolutions for irregular tumor boundaries.
- **Advanced Attention**: Configurable Coordinate (Spatial) or SEVector (Channel) attention.
- **Robust Training**: Adan Optimizer, Log-Cosh Dice Loss, Mixed Precision (AMP), 5-Fold CV.
- **Clinical Integrity**: pHash Deduplication, Physics-Informed Augmentation.
- **Deployment**: ONNX Export, INT8 Quantization.

---

## 1. Problem Statement & Solution

**Problem**: Baseline CNNs (arXiv:2504.21188) fail on irregular boundaries and suffer from data leakage.
**Solution**:
1.  **Deduplicate** data to remove cross-split leakage.
2.  **Deform** kernels using Dynamic Snake Convolutions.
3.  **Preserve Position** using Coordinate Attention.
4.  **Optimize** with Adan and Log-Cosh Dice Loss.

---

## 2. Usage Guide

### 2.1 Installation
```bash
pip install -r requirements.txt
```

### 2.2 Data Preparation (Deduplication)
```bash
python src/data_deduplication.py --data-dir ./data --remove-duplicates
```

### 2.3 Training (SOTA Mode)
Train with Mixed Precision and Physics-Informed Augmentation:
```bash
python src/train_phoenix.py \
    --model-type neurosnake \
    --mixed-precision \
    --epochs 100
```

### 2.4 Cross-Validation (Clinical Standard)
Run 5-Fold Stratified Cross-Validation:
```bash
python src/kfold_training.py --folds 5 --model neurosnake_ca
```

### 2.5 Deployment (ONNX)
Export for edge devices:
```bash
python src/export_onnx.py \
    --model-path results/neurosnake_best.h5 \
    --output-path deploy/model.onnx
```

---

## 3. Architecture Details

### 3.1 NeuroSnake
Combines:
- **SnakeConvBlock**: Dynamic Snake Convolutions.
- **CoordinateAttention**: For spatial awareness (default).
- **MobileViT**: For global context.

### 3.2 Optimizer & Loss
- **Adan**: Adaptive Nesterov Momentum.
- **Log-Cosh Dice Loss**: `log(cosh(1 - Dice))`. Smooth, robust to outliers.
- **Focal Loss**: Focuses on hard examples.

---

## 4. File Structure

```
project/
├── src/
│   ├── train_phoenix.py          # Main training with AMP
│   ├── kfold_training.py         # 5-Fold CV
│   ├── export_onnx.py            # ONNX Export
│   ├── phoenix_optimizer.py      # Adan, Log-Cosh Dice, Focal
│   ├── data_deduplication.py     # pHash Deduplication
│   ├── physics_informed_augmentation.py # MRI Augmentation
│   └── ...
├── models/
│   ├── neurosnake_model.py       # Main Architecture
│   ├── dynamic_snake_conv.py     # Deformable Conv
│   ├── coordinate_attention.py   # Spatial Attention
│   └── sevector_attention.py     # Channel Attention
└── ...
```

---

**Medical Disclaimer**: This system is for research purposes only.
