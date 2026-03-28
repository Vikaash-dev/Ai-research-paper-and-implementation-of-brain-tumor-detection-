#!/usr/bin/env python3
"""
Continuous Improvement Loop (Kaizen)
====================================

Orchestrates the training, validation, and improvement cycle.
Integrates:
1. Figshare External Validation (Real-World)
2. Simulation Benchmarking (Theoretical Gap)
3. Hyperparameter Optimization (Trial & Error)
"""

import os
import sys
import argparse
import tensorflow as tf
import numpy as np
import subprocess
import datetime

# Add root directory to path to allow importing 'models' and 'src'
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

try:
    from src.p1_features import HyperparameterOptimizer
    from src.simulation import SimulationEnv
    from models.neurosnake_model import create_neurosnake_model, SEVectorBlock, MobileViTBlock, SnakeConvBlock, DynamicSnakeConv2D
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Ensure you are running from the project root or have set PYTHONPATH.")
    # For now, we won't exit if imports fail, to allow recreation of dependencies
    # but in production this should exit.

# Configuration
FIGSHARE_DIR = os.path.join(ROOT_DIR, "data", "external", "figshare", "processed")
IMG_SIZE = (224, 224)
NUM_CLASSES = 3
BATCH_SIZE = 32
PROGRESS_FILE = os.path.join(ROOT_DIR, "PROGRESS_TRACKER.md")

def ensure_figshare_data():
    """Check if Figshare data exists, else run setup script."""
    if not os.path.exists(FIGSHARE_DIR) or not os.listdir(FIGSHARE_DIR):
        print("⚠️  Figshare data not found. Running setup script...")
        setup_script = os.path.join(ROOT_DIR, "tools", "setup_figshare.py")
        result = subprocess.run([sys.executable, setup_script], check=False)
        if result.returncode != 0:
            print("❌ Failed to setup Figshare data.")
            sys.exit(1)
    else:
        print("✅ Figshare data found.")

def load_data():
    """Load Figshare dataset."""
    print(f"📂 Loading data from {FIGSHARE_DIR}...")
    dataset = tf.keras.utils.image_dataset_from_directory(
        FIGSHARE_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical',
        shuffle=True
    )

    # Split into train/val/test (simplification: use 80/10/10 split)
    dataset_size = len(dataset)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)

    dataset = dataset.shuffle(1000)
    train_ds = dataset.take(train_size)
    remaining = dataset.skip(train_size)
    val_ds = remaining.take(val_size)
    test_ds = remaining.skip(val_size)

    # Optimize
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds

def model_builder(dropout_rate=0.3):
    """Builder function for HPO."""
    return create_neurosnake_model(
        input_shape=(*IMG_SIZE, 3),
        num_classes=NUM_CLASSES,
        dropout_rate=dropout_rate
    )

def log_progress(trial, theory, sim_acc, real_acc, params):
    """Log progress to markdown file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gap = theory - real_acc

    status = "🟢 Excellent" if gap < 0.05 else ("🟡 Good" if gap < 0.10 else "🔴 Needs Work")

    param_str = str(params).replace("\n", " ")

    row = f"| {timestamp} | {trial} | {theory:.4f} | {sim_acc:.4f} | {real_acc:.4f} | {param_str} | {gap:.4f} | {status} |\n"

    with open(PROGRESS_FILE, "a") as f:
        f.write(row)
    print(f"📝 Logged to {PROGRESS_FILE}")

def main():
    parser = argparse.ArgumentParser(description="Continuous Improvement Loop")
    parser.add_argument('--trials', type=int, default=5, help='Number of HPO trials')
    parser.add_argument('--epochs', type=int, default=5, help='Epochs per trial')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    args = parser.parse_args()

    # Update global batch size
    global BATCH_SIZE
    BATCH_SIZE = args.batch_size

    print("="*60)
    print("🔄 CONTINUOUS IMPROVEMENT LOOP (KAIZEN)")
    print("="*60)

    # 1. Setup Data
    ensure_figshare_data()
    train_ds, val_ds, test_ds = load_data()

    # 2. Simulation Benchmark
    print("\n" + "-"*40)
    print("🔬 SIMULATION BENCHMARK")
    print("-" * 40)
    sim = SimulationEnv(n_classes=NUM_CLASSES)
    theoretical_limit = sim.get_theoretical_limit(noise_std=0.15)
    print(f"Theoretical Accuracy Limit (Noise=0.15): {theoretical_limit*100:.2f}%")

    synthetic_ds = sim.get_synthetic_data(n_samples=1000, noise_std=0.15, img_size=(*IMG_SIZE, 3))
    syn_train = synthetic_ds.take(25).prefetch(tf.data.AUTOTUNE)
    syn_val = synthetic_ds.skip(25).prefetch(tf.data.AUTOTUNE)

    sim_model = model_builder()
    sim_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    sim_model.fit(syn_train, validation_data=syn_val, epochs=3, verbose=0)
    sim_loss, sim_acc = sim_model.evaluate(syn_val, verbose=0)
    print(f"   Model Simulation Accuracy: {sim_acc*100:.2f}%")

    # 3. Hyperparameter Optimization
    print("\n" + "-"*40)
    print("🎯 HYPERPARAMETER OPTIMIZATION")
    print("-" * 40)

    optimizer = HyperparameterOptimizer(
        model_fn=model_builder,
        train_dataset=train_ds,
        val_dataset=val_ds,
        metric='val_accuracy'
    )

    if optimizer.available:
        best_params = optimizer.optimize(n_trials=args.trials)
        print(f"   Best Params: {best_params}")
    else:
        print("⚠️  HPO not available. Using defaults.")
        best_params = {'learning_rate': 0.001, 'dropout_rate': 0.3}

    # 4. Final Training (Real World)
    print("\n" + "-"*40)
    print("🌍 REAL-WORLD VALIDATION")
    print("-" * 40)

    lr = best_params.get('learning_rate', 0.001)
    dropout = best_params.get('dropout_rate', 0.3)

    final_model = model_builder(dropout_rate=dropout)
    final_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks for final training
    checkpoint_path = os.path.join(ROOT_DIR, "models", "saved_models", "neurosnake_best.h5")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, verbose=1
        )
    ]

    final_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Load best model for evaluation
    if os.path.exists(checkpoint_path):
        print(f"📂 Loading best model from {checkpoint_path}")
        final_model = tf.keras.models.load_model(checkpoint_path, custom_objects={
            'DynamicSnakeConv2D': DynamicSnakeConv2D,
            'SnakeConvBlock': SnakeConvBlock,
            'SEVectorBlock': SEVectorBlock,
            'MobileViTBlock': MobileViTBlock
        })

    test_loss, test_acc = final_model.evaluate(test_ds, verbose=0)
    print(f"🏆 Final Test Accuracy (Best Model): {test_acc*100:.2f}%")

    # 5. Log Results
    log_progress(args.trials, theoretical_limit, sim_acc, test_acc, best_params)

if __name__ == "__main__":
    main()
