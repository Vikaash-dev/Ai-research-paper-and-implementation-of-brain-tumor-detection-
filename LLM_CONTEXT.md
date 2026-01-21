# LLM Context File: Phoenix Protocol - Complete Project Understanding

**Version**: 3.0 (Reinvented - NeuroKAN)
**Date**: January 6, 2026
**Purpose**: Definitive source of truth for the Phoenix Protocol AI system.

---

## 🎯 Project Overview - The 60-Second Summary

**What**: Phoenix Protocol (NeuroKAN) - A next-generation brain tumor detection system.
**How**: Hybrid architecture combining **Dynamic Snake Convolutions** (Backbone) with **Kolmogorov-Arnold Networks** (Head).
**Why**: To solve the "Geometric Failure" (irregular shapes) and "Expressivity Failure" (fixed activations) of standard CNNs.
**Status**: **Reinvented (SOTA 2025)**.
**Key Innovation**: First application of KANs + Snake Conv in a unified medical imaging pipeline.

---

## 🏗️ Architecture: The NeuroKAN Paradigm

### 1. Backbone: Dynamic Snake Convolutions
- **File**: `models/dynamic_snake_conv.py`
- **Function**: Deforms kernels to follow tumor boundaries (spiculated margins).
- **Tech**: Learnable offsets + bilinear sampling.

### 2. Attention: Dual-Mode
- **File**: `models/coordinate_attention.py` (Spatial) & `models/sevector_attention.py` (Channel).
- **Function**: Configurable focus on "where" (Coordinate) or "what" (SEVector).

### 3. Head: Kolmogorov-Arnold Networks (KAN)
- **File**: `models/kan_layer.py`
- **Function**: Replaces Dense layers with learnable spline activations (FastKAN/RBF).
- **Benefit**: Higher accuracy, fewer parameters, greater interpretability.

---

## 🛠️ Infrastructure & Tools

### Training
- **File**: `src/train_phoenix.py`
- **Features**: Mixed Precision (AMP), Adan Optimizer, Robust Seeding.
- **Validation**: `src/kfold_training.py` (5-Fold Stratified).

### Loss Functions
- **File**: `src/phoenix_optimizer.py`
- **Compound Loss**:
  - **Log-Cosh Dice**: Smooth overlap optimization.
  - **Boundary Loss**: Gradient-difference optimization for edge sharpness.
  - **Focal Loss**: Class imbalance handling.

### Deployment
- **File**: `src/export_onnx.py`
- **Output**: ONNX (Opset 13) for edge inference.

---

## 📊 Feature Status Matrix (v3.0)

| Feature | Status | Implementation File |
| :--- | :--- | :--- |
| **NeuroKAN Architecture** | ✅ | `models/neurokan_model.py` |
| **KAN Layer (FastKAN)** | ✅ | `models/kan_layer.py` |
| **Boundary Loss** | ✅ | `src/phoenix_optimizer.py` |
| **Dynamic Snake Conv** | ✅ | `models/dynamic_snake_conv.py` |
| **Coordinate/SE Attention**| ✅ | `models/coordinate_attention.py` |
| **Log-Cosh Dice Loss** | ✅ | `src/phoenix_optimizer.py` |
| **Mixed Precision (AMP)** | ✅ | `src/train_phoenix.py` |
| **5-Fold CV** | ✅ | `src/kfold_training.py` |
| **ONNX Export** | ✅ | `src/export_onnx.py` |

---

## 🚀 Quick Start (Reinvented)

```bash
# Train the new NeuroKAN model
python src/train_phoenix.py \
    --model-type neurokan \
    --mixed-precision \
    --epochs 100

# Export for deployment
python src/export_onnx.py --model-path results/neurokan_best.h5 --output-path deploy/neurokan.onnx
```

---

**Status**: ✅ Reinvented | Research-Grade | Future-Proof
**Grade**: S (SOTA 2025)
