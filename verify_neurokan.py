
import os
import sys
import tensorflow as tf

sys.path.insert(0, os.getcwd())

from models.neurokan_model import create_neurokan_model

def verify():
    print("Building NeuroKAN model...")
    try:
        model = create_neurokan_model(input_shape=(224, 224, 3), num_classes=4)
        model.summary()
        print("\n✅ NeuroKAN Model built successfully!")

        # Test forward pass
        print("Testing forward pass...")
        x = tf.random.normal((1, 224, 224, 3))
        y = model(x)
        print(f"Output shape: {y.shape}")
        assert y.shape == (1, 4)
        print("✅ Forward pass successful!")

    except Exception as e:
        print(f"❌ Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    verify()
