# Negative Analysis: Critical Failure Modes of NeuroSnake

**Date:** January 25, 2026
**Objective:** Deconstruct the proposed architectures using recent "Negative Results" literature to identify potential failure modes before clinical deployment.

---

## 1. Kolmogorov-Arnold Networks (KAN) Analysis

**Source Literature:** *Exploring the Limitations of Kolmogorov-Arnold Networks* (arXiv:2407.17790), *Efficient Training of KANs* (2025).

### 1.1 The "Curse of Dimensionality" in Vision
**Critique:** While KANs are efficient for low-dimensional physics problems, applying them to high-dimensional feature maps (e.g., 512 channels) introduces massive computational overhead.
*   **Our Implementation**: We apply `KANLinear` only at the *classification head* (Input dim: 512 -> 64).
*   **Risk**: If applied to convolutional layers (ConvKAN), the spline parameter count would explode ($C_{in} \times C_{out} \times GridSize$).
*   **Verdict**: Our hybrid design (CNN backbone + KAN head) mitigates this, but `NeuroSnake-KAN` is still 20% slower in inference than the Spectral baseline ($341ms$ vs $273ms$).

### 1.2 Spline Instability
**Critique:** B-splines are locally defined. If the input distribution shifts outside the grid range `[-1, 1]`, the gradients vanish or explode ("Grid Extrapolation Problem").
*   **Our Fix**: We use `LayerNormalization` before the KAN layer in `neuro_snake_kan.py`.
*   **Residual Risk**: If `Test-Time Training` pushes features too far, the spline optimization might diverge.

---

## 2. Liquid Neural Networks (LNN) Analysis

**Source Literature:** *A Comparative Study on Liquid Neural Networks* (arXiv:2510.07578).

### 2.1 The "Stiffness" of Neural ODEs
**Critique:** Solving ODEs during the forward pass requires numerical integration (Euler/Runge-Kutta). A stiff system (where gradients change rapidly) forces the solver to take tiny steps, increasing latency.
*   **Our Implementation**: We use a fixed-step `semi-implicit Euler` solver with `unfold_steps=3`.
*   **Risk**: 3 steps might be insufficient to capture complex dynamics, effectively reducing the "Liquid" layer to a ResNet block with weight sharing.
*   **Reality Check**: `Liquid-Snake` is robust, but computationally heavy (1.5M params vs 0.7M for Spectral).

---

## 3. Test-Time Training (TTT) Analysis

**Source Literature:** *Failures of Test-Time Adaptation* (ICML 2024 Workshops).

### 3.1 The "Collapsing Gradient" Problem
**Critique:** Optimizing on a single test sample can lead to mode collapse, where the model outputs the same class regardless of input (trivial solution to reconstruction loss).
*   **Our Implementation**: `TTTKANLinear` uses a simple reconstruction auxiliary task.
*   **Risk**: If the reconstruction task is too easy (identity mapping), the features won't improve. If too hard, the classifier degrades.
*   **Constraint**: TTT increases inference latency by $K \times$ (number of gradient steps).

---

## 4. Conclusion: The "No Free Lunch" Theorem

*   **Spectral**: Fast, but lacks local adaptability.
*   **KAN**: Parameter efficient, but slow and potentially unstable.
*   **Liquid**: Robust, but heavy.
*   **Hyper-Liquid**: The best compromise, but introduces a meta-learning complexity layer that is hard to debug.

**Recommendation**: Proceed with **Hyper-Liquid** for high-stakes clinical diagnosis where accuracy/robustness > speed. Use **Spectral** for mobile screening apps.
