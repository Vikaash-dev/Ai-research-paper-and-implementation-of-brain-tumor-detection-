## 2026-01-30 - OpenCV vs Scipy for Augmentation
**Learning:** `cv2.remap` and `cv2.GaussianBlur` are significantly faster (~3.8x - 4.6x) than `scipy.ndimage.map_coordinates` and `scipy.ndimage.gaussian_filter` for elastic deformation of images.
**Action:** Prefer OpenCV for image transformation and filtering operations in the data pipeline. Ensure `cv2.BORDER_REFLECT` is used to match Scipy's `reflect` mode (repeating edge pixels), while `cv2.BORDER_REFLECT_101` matches Scipy's `mirror`. Always cast coordinates to `float32` for `cv2.remap`.
