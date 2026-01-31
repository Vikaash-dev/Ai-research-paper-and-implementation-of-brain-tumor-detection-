## 2026-01-31 - OpenCV vs Scipy for Augmentation
**Learning:** `scipy.ndimage` operations like `map_coordinates` and `gaussian_filter` are significantly slower than `cv2` equivalents (`remap`, `GaussianBlur`) for image augmentation tasks. `cv2.remap` supports multi-channel images directly, avoiding Python loops.
**Action:** Use `cv2` for image processing pipelines where possible, especially for elastic deformations and large kernel filtering.
