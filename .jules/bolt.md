## 2024-10-24 - [Optimizing Image Augmentation]
**Learning:** `scipy.ndimage.map_coordinates` is ~2x slower than `cv2.remap` for elastic deformation. Since augmentation runs on-the-fly during training, this significantly impacts training throughput.
**Action:** Prefer OpenCV's `remap` or `warpAffine` over `scipy.ndimage` for geometric transformations in the data pipeline.
