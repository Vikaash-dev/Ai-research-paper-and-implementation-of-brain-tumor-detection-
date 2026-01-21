import tensorflow as tf
from tensorflow.keras import mixed_precision

print("Mixed Precision Policy:", mixed_precision.global_policy().name)
