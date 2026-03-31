## 2026-01-26 - OpenCV vs Scipy for Augmentation
**Learning:** Replaced `scipy.ndimage.gaussian_filter` and `map_coordinates` with `cv2.GaussianBlur` and `cv2.remap` for physics-informed augmentation.
- `cv2.remap` with `borderMode=cv2.BORDER_REFLECT` exactly matches `scipy.ndimage.map_coordinates` with `mode='reflect'`.
- Performance Improvement: Elastic Deformation ~6x faster (27ms -> 4.4ms), Intensity Inhomogeneity ~4x faster (56ms -> 13ms).
**Action:** Prefer OpenCV for image transformations where possible, especially in augmentation pipelines. Ensure correct border mode mapping when porting from Scipy.
