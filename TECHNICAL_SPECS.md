# Technical Specifications

## System Requirements

### Minimum Requirements
- **OS**: Windows 10, macOS 10.14+, Ubuntu 18.04+
- **CPU**: Intel Core i5 or equivalent (AVX2 support recommended)
- **RAM**: 8 GB
- **Storage**: 10 GB free space
- **Python**: 3.10+
- **GPU**: Not required (CPU training supported, but slow)

### Recommended Requirements (Production)
- **OS**: Ubuntu 22.04 LTS (Containerized)
- **CPU**: Intel Core i7/i9 or AMD Ryzen 7/9
- **RAM**: 32 GB+
- **Storage**: 50 GB SSD
- **Python**: 3.10+
- **GPU**: NVIDIA GPU with 8+ GB VRAM (RTX 3070, A100, T4)
- **CUDA**: 11.8 or higher
- **cuDNN**: 8.6 or higher

## Software Dependencies

### Core Dependencies
```
tensorflow>=2.10.0
keras>=2.10.0
numpy>=1.23.0
pandas>=1.5.0
opencv-python-headless>=4.6.0
Pillow>=9.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.1.0
scipy>=1.9.0
imagehash>=4.3.0
tf2onnx>=1.14.0
onnx>=1.13.0
optuna>=3.1.0
fastapi>=0.95.0
uvicorn>=0.21.0
```

## Model Architecture

### Input Specifications
- **Input Shape**: (224, 224, 3)
- **Color Space**: RGB
- **Pixel Range**: [0, 1] (normalized)
- **Data Type**: float32 / float16 (Mixed Precision)

### NeuroKAN Architecture (SOTA)

**Backbone (Dynamic Snake Convolution):**
- **Stem**: Conv2D(32, 3x3), BatchNorm, ReLU
- **Stage 1**: SnakeConv(64), CoordinateAttention(64), MaxPool
- **Stage 2**: SnakeConv(128), CoordinateAttention(128), MaxPool
- **Stage 3**: SnakeConv(256), CoordinateAttention(256), MaxPool
- **Stage 4**: SnakeConv(512), CoordinateAttention(512), MaxPool

**Classification Head (NeuroKAN):**
- GlobalAveragePooling
- **Layer 1**: KANDense(256, grid=5, spline=3) + Dropout(0.3)
- **Layer 2**: KANDense(128, grid=5, spline=3) + Dropout(0.3)
- **Output**: Dense(4, softmax)

**Mechanism:**
- **Snake Conv**: Learns deformable offsets $\Delta p$ to trace irregular boundaries.
- **KAN**: Learns activation functions $\phi(x)$ (B-splines) on edges for higher expressivity.

### Model Statistics
- **Total Parameters**: ~3.3 Million
- **Model Size**: ~13 MB (FP32), ~4 MB (INT8)
- **Inference Time (T4 GPU)**: ~15ms per image

## Training Configuration

### Hyperparameters (Default)

```python
# Image Parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

# Training Parameters
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3

# Optimizer
# Adan (SOTA) or AdamW (Baseline)
optimizer = Adan(
    learning_rate=0.001,
    beta1=0.98,
    beta2=0.92,
    beta3=0.99,
    weight_decay=0.02,
    global_clipnorm=1.0
)

# Loss Function (Compound)
loss = FocalLoss() + LogCoshDiceLoss() + 0.5 * BoundaryLoss()
```

### Data Augmentation (Physics-Informed)

- **Elastic Deformation**: Simulates tissue shifting ($\alpha \in [30, 40], \sigma=5$).
- **Rician Noise**: Simulates MRI sensor noise ($\sigma \in [0.01, 0.05]$).
- **Bias Field**: Simulates coil intensity inhomogeneity.
- **Ghosting**: Simulates motion artifacts.

## Performance Metrics

### Classification Metrics

- **Accuracy**: Overall correctness.
- **Precision/Recall**: Weighted average.
- **F1-Score**: Harmonic mean.
- **Specificity**: TN / (TN + FP) (Macro-averaged).
- **MCC**: Matthews Correlation Coefficient (Robust to imbalance).

### Expected Performance (NeuroKAN)

| Metric | Target Range |
|--------|----------------|
| Accuracy | > 98.0% |
| F1-Score | > 97.5% |
| Specificity | > 98.5% |
| MCC | > 0.95 |

## Deployment Specifications

### API Serving (FastAPI)
- **Endpoint**: `POST /predict`
- **Input**: `multipart/form-data` (Image file)
- **Output**: JSON Report (Class, Confidence, Uncertainty, Recommendation)
- **Container**: Docker (tensorflow/tensorflow:2.15.0-gpu)

### Edge Deployment (ONNX/TFLite)
- **Format**: ONNX Opset 13 or TFLite INT8
- **Quantization**: Post-Training Quantization (PTQ) with representative dataset calibration.
- **Target**: Mobile/IoT devices.

---

**Last Updated**: January 2026  
**Document Version**: 3.2 (Production SOTA)
