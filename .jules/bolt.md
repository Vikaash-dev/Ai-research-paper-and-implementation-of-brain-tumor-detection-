## 2026-02-06 - [Optimized Augmentation]
**Learning:** `cv2.GaussianBlur` and `cv2.remap` are significantly faster (~3x) than `scipy.ndimage` equivalents for elastic deformations. However, `cv2.GaussianBlur` requires strict positional arguments for `sigmaX` and `sigmaY` in Python bindings to avoid overload ambiguity. Also, `cv2.remap` requires float32 maps.
**Action:** Always prefer OpenCV for image transformations but be careful with argument types and boundary conditions (use `cv2.BORDER_CONSTANT` to match zero-padding).
