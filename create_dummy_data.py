
import numpy as np
from PIL import Image
import os

for category in ['tumor', 'no_tumor']:
    for split in ['train', 'validation', 'test']:
        dir_path = f"data/{split}/{category}"
        # Create 5 dummy images per category
        for i in range(5):
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(img).save(os.path.join(dir_path, f"dummy_{i}.jpg"))
