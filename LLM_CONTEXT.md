# LLM Context: NeuroSnake Research System State

**Date:** January 25, 2026
**Status:** Phase 5 Complete (Grand Unification)

## 1. System Architecture Overview

The repository hosts a unified framework for "NeuroSnake" architectures, designed to solve the "Stability-Accuracy-Efficiency" trilemma in medical imaging.

### 1.1 Model Registry (`src/models/`)

| Model | Core Mechanism | Parameter Count | Key Innovation |
|-------|----------------|-----------------|----------------|
| **Hyper-Liquid Snake** | `HyperLiquidConv2D` | 1.54M | Meta-learning of ODE time-constants ($\tau$) for contrast adaptation. |
| **NeuroSnake-KAN** | `KANLinear` | 0.94M | B-spline activation functions replacing MLPs for efficiency. |
| **Liquid-Snake** | `EfficientLiquidConv2D` | 1.54M | Continuous-time dynamics for noise robustness. |
| **NeuroSnake-Spectral** | `SpectralGatingBlock` | 0.78M | FFT-based global mixing with $O(N \log N)$ complexity. |

### 1.2 Operational Capabilities

*   **Training (`src/train_phoenix.py`)**: Supports all 4 architectures via `--model-type`. Features a **Synthetic Data Fallback** for CI/CD.
*   **Simulation (`tools/`)**: Validated simulation scripts for Noise (Liquid), Contrast (Hyper), and OOD (TTT) scenarios.
*   **Deployment (`start_cloud_training.sh`)**: One-click orchestration for Deepnote/Camber environments.

## 2. Codebase Statistics

*   **Total Models**: 4 Research Variants + 1 Baseline.
*   **Core Layers**:
    *   `SnakeConvBlock`: 4 per model.
    *   `EfficientLiquidConv2D`: 3 per Liquid model.
    *   `KANLinear`: 2 per KAN model.
*   **Input Resolution**: Fixed at 224x224 (Hardcoded in `config.py` and `analyze_codebase.py`).

## 3. Known Limitations (Self-Reported)

1.  **Fixed Resolution**: The `SpectralGatingBlock` relies on `tf.signal.rfft2d` which implies spatial dependencies that may not generalize zero-shot to different resolutions without resizing.
2.  **Simulation Bias**: "Robustness" metrics are currently derived from synthetic noise injection (`tools/generate_liquid_simulation.py`), not real clinical artifacts.
3.  **Hyperparameter Sensitivity**: The `tau` range in `HyperLiquid` is clamped to `[0.01, 10.0]`. If the network predicts values near boundaries, gradients may vanish.

## 4. File Map

*   `src/models/`: Neural architectures.
*   `tools/`: Research agents (Tavily search, benchmarking).
*   `research_artifacts/`: Generated papers and logs.
