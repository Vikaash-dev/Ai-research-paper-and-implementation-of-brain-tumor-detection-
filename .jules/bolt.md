## 2026-02-02 - OpenCV vs Scipy for Augmentation
**Learning:** Replacing `scipy.ndimage` (`gaussian_filter`, `map_coordinates`) with `cv2` (`GaussianBlur`, `remap`) yielded ~4x speedup (0.41s->0.11s for elastic, 0.78s->0.17s for inhomogeneity). `cv2` requires explicit `float32` casting for maps.
**Action:** Prefer `cv2` for image processing pipelines, especially inside training loops.
