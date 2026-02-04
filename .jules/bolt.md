# Bolt's Journal

## 2024-05-23 - Scipy vs OpenCV for Image Augmentation
**Learning:** `scipy.ndimage` functions (`gaussian_filter`, `map_coordinates`) are significantly slower than their OpenCV equivalents (`cv2.GaussianBlur`, `cv2.remap`) for elastic deformation augmentation.
**Action:** Always prefer OpenCV for image transformations when possible. Replaced `scipy` implementation with `cv2` achieving ~3.9x speedup.
