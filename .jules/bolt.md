## 2026-02-03 - OpenCV vs Scipy for Augmentation
**Learning:** `scipy.ndimage` operations (`gaussian_filter`, `map_coordinates`) are significantly slower (5x-6x) than equivalent OpenCV operations (`cv2.GaussianBlur`, `cv2.remap`) for elastic deformations in augmentation pipelines.
**Action:** Always prefer OpenCV for on-the-fly image augmentation, especially for heavy operations like dense grid interpolation. Ensure inputs are cast to `float32` for `cv2`.
