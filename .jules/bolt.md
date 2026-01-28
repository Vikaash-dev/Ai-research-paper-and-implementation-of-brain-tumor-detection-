## 2026-01-28 - OpenCV vs Scipy for Data Augmentation
**Learning:** `cv2.remap` and `cv2.GaussianBlur` are significantly faster (5-6x) than `scipy.ndimage.map_coordinates` and `gaussian_filter` for elastic deformations and large kernel blurs in this environment.
**Action:** Prefer OpenCV implementations for image processing tasks, especially those involving dense pixel manipulations like warping or large convolutions.
