## 2024-05-22 - OpenCV vs SciPy for Augmentation
**Learning:** OpenCV's `cv2.remap` is ~5x faster than `scipy.ndimage.map_coordinates` for elastic deformations, especially because it handles multi-channel images natively (avoiding Python loops) and uses optimized C++ implementations. `cv2.GaussianBlur` is also ~4x faster than `scipy.ndimage.gaussian_filter`.
**Action:** Always prefer OpenCV for geometric transformations and filtering in data pipelines. Ensure maps are cast to `float32` for `cv2.remap`.
