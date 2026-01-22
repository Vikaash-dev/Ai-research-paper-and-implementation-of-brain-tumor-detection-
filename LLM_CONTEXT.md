# LLM Context File: Phoenix Protocol - Complete Project Understanding

**Version**: 3.3 (Final Production Release)
**Date**: January 06, 2026
**Purpose**: Definitive source of truth for the Phoenix Protocol AI system.

---

## 🎯 Project Overview - The 60-Second Summary

**What**: Phoenix Protocol (NeuroKAN) - A next-generation brain tumor detection system.
**How**: Hybrid architecture combining **Dynamic Snake Convolutions** (Backbone) with **Kolmogorov-Arnold Networks** (Head).
**Why**: To solve the "Geometric Failure" (irregular shapes) and "Expressivity Failure" (fixed activations) of standard CNNs.
**Status**: **Production-Ready (SOTA 2025)**.
**Key Innovation**: First application of KANs + Snake Conv in a unified medical imaging pipeline.

---

## 🏗️ Architecture: The NeuroKAN Paradigm

### 1. Backbone: Dynamic Snake Convolutions
- **File**: `models/dynamic_snake_conv.py`
- **Function**: Deforms kernels to follow tumor boundaries (spiculated margins).
- **Tech**: Learnable offsets + bilinear sampling + L2 Regularization.

### 2. Attention: Dual-Mode
- **File**: `models/coordinate_attention.py` (Spatial) & `models/sevector_attention.py` (Channel).
- **Function**: Configurable focus on "where" (Coordinate) or "what" (SEVector).

### 3. Head: Kolmogorov-Arnold Networks (KAN)
- **File**: `models/kan_layer.py`
- **Function**: Replaces Dense layers with learnable spline activations (FastKAN/RBF).
- **Benefit**: Higher accuracy, fewer parameters, greater interpretability.

---

## 🛠️ Infrastructure & Tools

### Training & Optimization
- **File**: `src/train_phoenix.py` (Main Loop), `src/hyperparameter_tuning.py` (Optuna HPO).
- **Features**: Mixed Precision (AMP), Adan/AdamW Optimizer, Robust Seeding, Gradient Clipping.
- **Validation**: `src/kfold_training.py` (5-Fold Stratified).

### Security & Quality
- **File**: `src/security_utils.py`.
- **Features**: SHA-256 Model Integrity Verification, Rowhammer Anomaly Detection.
- **File**: `src/data_validation.py`.
- **Features**: Corrupt image detection, Format validation, Class balance reporting.

### Deployment & Production
- **Serving**: `src/serve.py` (FastAPI) for real-time inference.
- **Docker**: `Dockerfile` provided for reproducible deployment.
- **CI/CD**: `.github/workflows/ci.yml` for automated testing.
- **Export**: `src/export_onnx.py` (ONNX) and `src/int8_quantization.py` (TFLite INT8).

---

## 📊 Feature Status Matrix (v3.3)

| Feature | Status | Implementation File |
| :--- | :--- | :--- |
| **NeuroKAN Architecture** | ✅ | `models/neurokan_model.py` |
| **KAN Layer (FastKAN)** | ✅ | `models/kan_layer.py` |
| **Boundary Loss** | ✅ | `src/phoenix_optimizer.py` |
| **Hyperparameter Tuning (HPO)**| ✅ | `src/hyperparameter_tuning.py` |
| **Dynamic Snake Conv** | ✅ | `models/dynamic_snake_conv.py` |
| **Coordinate/SE Attention**| ✅ | `models/coordinate_attention.py` |
| **Log-Cosh Dice Loss** | ✅ | `src/phoenix_optimizer.py` |
| **Mixed Precision (AMP)** | ✅ | `src/train_phoenix.py` |
| **5-Fold CV** | ✅ | `src/kfold_training.py` |
| **ONNX Export** | ✅ | `src/export_onnx.py` |
| **INT8 Quantization** | ✅ | `src/int8_quantization.py` |
| **API Server** | ✅ | `src/serve.py` |
| **Security Utils** | ✅ | `src/security_utils.py` |
| **Data Validation** | ✅ | `src/data_validation.py` |

---

## 🚀 Quick Start (Reinvented)

```bash
# Validate Data
python src/data_validation.py --data-dir ./data

# Tune Hyperparameters
python src/hyperparameter_tuning.py --trials 20

# Train with optimized settings
python src/train_phoenix.py \
    --model-type neurokan \
    --mixed-precision \
    --optimizer adan \
    --epochs 100

# Run API Server
python src/serve.py
```

---

**Status**: ✅ Reinvented | Production-Ready | Future-Proof
**Grade**: S+ (SOTA 2025)
