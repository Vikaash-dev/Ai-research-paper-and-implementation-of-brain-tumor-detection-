#!/usr/bin/env python3
"""
Figshare Brain Tumor Dataset Setup
==================================

Downloads and prepares the brain tumor dataset from Figshare (Cheng et al.).
URL: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

Fallback: Generates mock data if download fails (due to WAF/Network issues).
"""

import os
import zipfile
import requests
import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm
import glob
import random

# Configuration
DATASET_URL = "https://figshare.com/ndownloader/articles/1512427/versions/5"
BASE_DIR = "data/external/figshare"
RAW_DIR = os.path.join(BASE_DIR, "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")

CLASSES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}

def download_file(url, target_path):
    print(f"⬇️  Downloading dataset from {url}...")
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, stream=True, headers=headers)

        if response.status_code == 202 or 'x-amzn-waf-action' in response.headers:
            print("❌ Download blocked by WAF (Amazon Challenge).")
            return False

        total_size = int(response.headers.get('content-length', 0))
        if total_size == 0:
            print("❌ Download returned 0 bytes.")
            return False

        with open(target_path, 'wb') as f, tqdm(total=total_size, unit='iB', unit_scale=True) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                bar.update(size)
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False

def extract_zip(zip_path, target_dir):
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
        return True
    except zipfile.BadZipFile:
        print(f"❌ {zip_path} is not a valid zip file.")
        return False

def convert_mat_to_png(mat_path, output_base_dir):
    try:
        with h5py.File(mat_path, 'r') as f:
            if 'cjdata' not in f: return False
            cjdata = f['cjdata']
            label = int(np.array(cjdata['label'])[0,0])
            image_data = np.array(cjdata['image'])
    except OSError:
        try:
            from scipy.io import loadmat
            mat = loadmat(mat_path)
            cjdata = mat['cjdata']
            label = int(cjdata['label'][0][0][0][0])
            image_data = cjdata['image'][0][0]
        except Exception:
            return False

    image_data = image_data.astype(float)
    image_data = (image_data - np.min(image_data)) / (np.max(image_data) - np.min(image_data)) * 255.0
    image_data = image_data.astype(np.uint8)

    class_name = CLASSES.get(label, "unknown")
    class_dir = os.path.join(output_base_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)

    file_name = os.path.basename(mat_path).replace('.mat', '.png')
    save_path = os.path.join(class_dir, file_name)
    Image.fromarray(image_data).save(save_path)
    return True

def generate_mock_data(output_dir, n_samples=300):
    """Generate mock data if real download fails."""
    print("⚠️  Generating MOCK DATA for demonstration...")
    print("   (To use real data, manually place dataset.zip in data/external/figshare/raw/)")

    for i in range(n_samples):
        label = (i % 3) + 1 # 1, 2, 3
        class_name = CLASSES[label]

        # Create random noise image
        img_array = np.random.randint(0, 255, (224, 224), dtype=np.uint8)

        # Add a "tumor" shape based on class to make it learnable
        cx, cy = 112, 112
        if label == 1: # Meningioma (Circle)
            for x in range(224):
                for y in range(224):
                    if (x-cx)**2 + (y-cy)**2 < 400:
                        img_array[x,y] = 255
        elif label == 2: # Glioma (Square)
            img_array[80:144, 80:144] = 255
        elif label == 3: # Pituitary (Triangle-ish)
             for x in range(80, 144):
                 for y in range(x-40, x+40):
                     if 0 <= y < 224:
                        img_array[x,y] = 255

        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        Image.fromarray(img_array).save(os.path.join(class_dir, f"mock_{i}.png"))

    print(f"✅ Generated {n_samples} mock images in {output_dir}")

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    zip_path = os.path.join(RAW_DIR, "dataset.zip")

    success = False
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) == 0:
        success = download_file(DATASET_URL, zip_path)
    else:
        success = True # Exists and not empty

    if success:
        if extract_zip(zip_path, RAW_DIR):
            sub_zips = glob.glob(os.path.join(RAW_DIR, "*.zip"))
            for sub_zip in [z for z in sub_zips if z != zip_path]:
                extract_zip(sub_zip, RAW_DIR)

            mat_files = glob.glob(os.path.join(RAW_DIR, "**", "*.mat"), recursive=True)
            if mat_files:
                count = 0
                print(f"🔄 Converting {len(mat_files)} files...")
                for mat_file in tqdm(mat_files):
                    if convert_mat_to_png(mat_file, PROCESSED_DIR):
                        count += 1
                print(f"✅ Converted {count} images to {PROCESSED_DIR}")
                return
            else:
                print("❌ No .mat files found after extraction.")
        else:
             print("❌ Extraction failed.")

    # Fallback
    generate_mock_data(PROCESSED_DIR)

if __name__ == "__main__":
    main()
