
import time
import numpy as np
import tensorflow as tf
from src.physics_informed_augmentation import PhysicsInformedAugmentation

def benchmark():
    print("Benchmarking PhysicsInformedAugmentation...")

    img_height, img_width = 224, 224
    augmentor = PhysicsInformedAugmentation(apply_probability=1.0) # Force augmentations for stress test

    # Create dummy data
    image_np = np.random.rand(img_height, img_width, 3).astype(np.float32)
    image_tf = tf.convert_to_tensor(image_np)

    # 1. Benchmark Numpy version
    start_time = time.time()
    iterations = 50
    for _ in range(iterations):
        _ = augmentor.augment(image_np)
    end_time = time.time()
    avg_numpy = (end_time - start_time) / iterations
    print(f"Numpy implementation average time: {avg_numpy:.4f} seconds")

    # 2. Benchmark TF version (Wrapped in py_function as currently done)
    @tf.function
    def wrapped_augment(img):
        def numpy_augment(x):
            return augmentor.augment(x.numpy()).astype(np.float32)
        return tf.py_function(numpy_augment, [img], tf.float32)

    # Warmup
    _ = wrapped_augment(image_tf)

    start_time = time.time()
    for _ in range(iterations):
        _ = wrapped_augment(image_tf)
    end_time = time.time()
    avg_tf_wrapped = (end_time - start_time) / iterations
    print(f"TF Wrapped (py_function) average time: {avg_tf_wrapped:.4f} seconds")

    # 3. Benchmark TF Native version
    @tf.function
    def native_augment(img):
        return augmentor.augment_tf(img)

    # Warmup
    _ = native_augment(image_tf)

    start_time = time.time()
    for _ in range(iterations):
        _ = native_augment(image_tf)
    end_time = time.time()
    avg_tf_native = (end_time - start_time) / iterations
    print(f"TF Native (augment_tf) average time: {avg_tf_native:.4f} seconds")

    print(f"Speedup vs Numpy: {avg_numpy / avg_tf_native:.2f}x")
    print(f"Speedup vs Wrapped: {avg_tf_wrapped / avg_tf_native:.2f}x")

    return avg_numpy, avg_tf_wrapped, avg_tf_native

if __name__ == "__main__":
    benchmark()
