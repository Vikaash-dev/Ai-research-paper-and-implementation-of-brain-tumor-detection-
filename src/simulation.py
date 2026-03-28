"""
Simulation Environment
======================

Generates synthetic data and calculates theoretical performance limits
based on signal-to-noise ratio. Used for "Simulated vs Current" benchmarking.
"""

import tensorflow as tf
import numpy as np
from scipy.stats import norm
import math

class SimulationEnv:
    def __init__(self, n_classes=3, signal_strength=1.0):
        self.n_classes = n_classes
        self.signal_strength = signal_strength

    def get_theoretical_limit(self, noise_std: float) -> float:
        """
        Calculate theoretical max accuracy based on Bayes Error Rate.
        """
        if noise_std <= 1e-9:
            return 1.0

        half_dist = self.signal_strength / 2.0
        z = half_dist / noise_std
        prob_correct = norm.cdf(z)
        limit = max(prob_correct, 1.0 / self.n_classes)
        return float(limit)

    def get_synthetic_data(
        self,
        n_samples=1000,
        noise_std=0.15,
        img_size=(224, 224, 3)
    ) -> tf.data.Dataset:
        """
        Generate synthetic image data with controlled noise.
        """
        X = []
        y = []

        print(f"🧪 Generating {n_samples} synthetic samples (Noise={noise_std})...")

        for i in range(n_samples):
            label = i % self.n_classes
            signal = np.zeros(img_size)
            h, w, c = img_size
            cx, cy = w // 2, h // 2

            if label == 0: # Square Top-Left
                signal[40:80, 40:80, :] = self.signal_strength
            elif label == 1: # Center
                signal[cy-20:cy+20, cx-20:cx+20, :] = self.signal_strength
            else: # Square Bottom-Right
                signal[h-80:h-40, w-80:w-40, :] = self.signal_strength

            noise = np.random.normal(0, noise_std, img_size)
            image = np.clip(signal + noise, 0, 1)
            X.append(image)
            y.append(label)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        y_onehot = tf.keras.utils.to_categorical(y, self.n_classes)

        dataset = tf.data.Dataset.from_tensor_slices((X, y_onehot))
        dataset = dataset.batch(32)
        return dataset
