## 2026-01-29 - OpenCV vs Scipy for Augmentation
**Learning:** scikit-image/scipy operations like `map_coordinates` and `gaussian_filter` are significantly slower (~4x) than their OpenCV equivalents (`remap`, `GaussianBlur`) for real-time data augmentation.
**Action:** Always prefer OpenCV implementations for high-frequency image transformations in the data pipeline.
