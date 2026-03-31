
import time
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates
from src.physics_informed_augmentation import PhysicsInformedAugmentation

# Original implementation copies for reference/baseline
def original_elastic_deformation(image, alpha=35, sigma=5, random_state=None):
    if random_state is None:
        random_state = np.random.RandomState()

    shape = image.shape[:2]

    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

    if len(image.shape) == 3:
        deformed = np.zeros_like(image)
        for i in range(image.shape[2]):
            deformed[:, :, i] = map_coordinates(image[:, :, i], indices, order=1, mode='reflect').reshape(shape)
    else:
        deformed = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)

    return deformed

def original_intensity_inhomogeneity(image, strength=0.3, random_state=None):
    if random_state is None:
        random_state = np.random.RandomState()

    shape = image.shape[:2]
    bias_field = random_state.randn(*shape)
    bias_field = gaussian_filter(bias_field, sigma=shape[0] / 4)

    bias_field = (bias_field - bias_field.min()) / (bias_field.max() - bias_field.min())
    bias_field = 1 + strength * (bias_field - 0.5) * 2

    if len(image.shape) == 3:
        bias_field = np.expand_dims(bias_field, axis=-1)

    result = image * bias_field
    result = np.clip(result, 0, 1)
    return result

def benchmark_comparison():
    image = np.random.rand(224, 224, 3).astype(np.float32)
    random_state = np.random.RandomState(42)

    augmentor = PhysicsInformedAugmentation()

    print("Benchmarking Optimization (Actual Codebase)...")

    # --- Elastic Deformation ---
    print("\nElastic Deformation:")

    # Warmup and correctness check
    rs = np.random.RandomState(42)
    orig = original_elastic_deformation(image.copy(), random_state=rs)
    rs = np.random.RandomState(42)
    opt = augmentor.elastic_deformation(image.copy(), random_state=rs)

    # Note: outputs won't be identical due to different Gaussian implementations
    print(f"Shapes match: {orig.shape == opt.shape}")
    print(f"Diff Mean: {np.mean(np.abs(orig - opt)):.6f}")

    n_runs = 100

    start = time.time()
    for _ in range(n_runs):
        original_elastic_deformation(image)
    orig_time = (time.time() - start) / n_runs
    print(f"Original (scipy): {orig_time*1000:.2f} ms")

    start = time.time()
    for _ in range(n_runs):
        augmentor.elastic_deformation(image)
    opt_time = (time.time() - start) / n_runs
    print(f"Optimized (cv2):   {opt_time*1000:.2f} ms")
    print(f"Speedup: {orig_time/opt_time:.2f}x")

    # --- Intensity Inhomogeneity ---
    print("\nIntensity Inhomogeneity:")

    start = time.time()
    for _ in range(n_runs):
        original_intensity_inhomogeneity(image)
    orig_time = (time.time() - start) / n_runs
    print(f"Original (scipy): {orig_time*1000:.2f} ms")

    start = time.time()
    for _ in range(n_runs):
        augmentor.intensity_inhomogeneity(image)
    opt_time = (time.time() - start) / n_runs
    print(f"Optimized (cv2):   {opt_time*1000:.2f} ms")
    print(f"Speedup: {orig_time/opt_time:.2f}x")

if __name__ == "__main__":
    benchmark_comparison()
