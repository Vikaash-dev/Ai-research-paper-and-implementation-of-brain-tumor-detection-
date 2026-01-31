
import time
import numpy as np
from src.physics_informed_augmentation import PhysicsInformedAugmentation
import cv2

def benchmark():
    # Setup
    augmentor = PhysicsInformedAugmentation()
    image = np.random.rand(224, 224, 3).astype(np.float32)

    print("Benchmarking PhysicsInformedAugmentation...")

    # Warmup
    augmentor.elastic_deformation(image)

    # Measure elastic_deformation
    n_runs = 50
    start_time = time.time()
    for _ in range(n_runs):
        augmentor.elastic_deformation(image)
    end_time = time.time()

    avg_time = (end_time - start_time) / n_runs
    print(f"Elastic Deformation: {avg_time*1000:.2f} ms per call")

    # Measure intensity_inhomogeneity
    start_time = time.time()
    for _ in range(n_runs):
        augmentor.intensity_inhomogeneity(image)
    end_time = time.time()

    avg_time = (end_time - start_time) / n_runs
    print(f"Intensity Inhomogeneity: {avg_time*1000:.2f} ms per call")

if __name__ == "__main__":
    benchmark()
