
import time
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates
from src.physics_informed_augmentation import PhysicsInformedAugmentation

def elastic_deformation_scipy(image, alpha, sigma, random_state):
    shape = image.shape[:2]

    # Generate random displacement fields
    dx = gaussian_filter(
        (random_state.rand(*shape) * 2 - 1),
        sigma,
        mode="constant",
        cval=0
    ) * alpha

    dy = gaussian_filter(
        (random_state.rand(*shape) * 2 - 1),
        sigma,
        mode="constant",
        cval=0
    ) * alpha

    # Create meshgrid
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

    # Apply deformation to each channel
    if len(image.shape) == 3:
        deformed = np.zeros_like(image)
        for i in range(image.shape[2]):
            deformed[:, :, i] = map_coordinates(
                image[:, :, i],
                indices,
                order=1,
                mode='reflect'
            ).reshape(shape)
    else:
        deformed = map_coordinates(
            image,
            indices,
            order=1,
            mode='reflect'
        ).reshape(shape)

    return deformed

def benchmark():
    H, W = 224, 224
    C = 3
    image = np.random.rand(H, W, C).astype(np.float32)
    alpha = 30.0
    sigma = 5.0
    random_state = np.random.RandomState(42)

    augmentor = PhysicsInformedAugmentation()

    # Warmup
    elastic_deformation_scipy(image, alpha, sigma, random_state)
    augmentor.elastic_deformation(image, alpha, sigma, random_state)

    N = 50

    start = time.time()
    for _ in range(N):
        elastic_deformation_scipy(image, alpha, sigma, random_state)
    scipy_time = time.time() - start

    start = time.time()
    for _ in range(N):
        augmentor.elastic_deformation(image, alpha, sigma, random_state)
    cv2_time = time.time() - start

    print(f"Scipy time ({N} runs): {scipy_time:.4f}s")
    print(f"CV2 time ({N} runs):   {cv2_time:.4f}s")
    print(f"Speedup: {scipy_time / cv2_time:.2f}x")

if __name__ == "__main__":
    benchmark()
