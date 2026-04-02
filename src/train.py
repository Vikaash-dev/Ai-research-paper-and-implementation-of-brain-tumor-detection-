"""
Training Script for Brain Tumor Detection Model
Trains the CNN model on brain MRI images
"""

import os
import sys
import numpy as np
import tensorflow as tf
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models.cnn_model import create_cnn_model, compile_model, create_callbacks, get_model_summary
from src.data_preprocessing import create_data_generators, load_dataset_from_directory, split_dataset, create_tf_dataset, augment_image


def set_seeds(seed=config.RANDOM_SEED):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seeds set to {seed}")


def train_model_with_generators():
    """
    Train model using data generators
    Best for when data is organized in directories
    """
    print("\n" + "="*80)
    print("TRAINING BRAIN TUMOR DETECTION MODEL WITH DATA GENERATORS")
    print("="*80 + "\n")
    
    # Set random seeds
    set_seeds()
    
    # Create data generators
    print("Creating data generators...")
    try:
        train_gen, val_gen, test_gen = create_data_generators()
        
        print(f"\nTraining samples: {train_gen.samples}")
        print(f"Validation samples: {val_gen.samples}")
        print(f"Test samples: {test_gen.samples}")
        print(f"Number of classes: {train_gen.num_classes}")
        print(f"Class indices: {train_gen.class_indices}")
        
    except Exception as e:
        print(f"Error creating data generators: {e}")
        print("\nPlease ensure your data is organized as:")
        print("  data/train/tumor/")
        print("  data/train/no_tumor/")
        print("  data/validation/tumor/")
        print("  data/validation/no_tumor/")
        print("  data/test/tumor/")
        print("  data/test/no_tumor/")
        return None
    
    # Create model
    print("\nCreating model...")
    model = create_cnn_model()
    model = compile_model(model)
    get_model_summary(model)
    
    # Create callbacks
    callbacks = create_callbacks()
    
    # Calculate steps per epoch
    steps_per_epoch = train_gen.samples // config.BATCH_SIZE
    validation_steps = val_gen.samples // config.BATCH_SIZE
    
    # Train model
    print("\nStarting training...")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Validation steps: {validation_steps}\n")
    
    start_time = datetime.now()
    
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=config.EPOCHS,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    end_time = datetime.now()
    training_time = end_time - start_time
    
    print(f"\nTraining completed in {training_time}")
    print(f"Model saved to {config.MODEL_PATH}")
    
    return history, model


def split_tf_dataset(dataset, dataset_size=None, train_split=0.7, val_split=0.15, test_split=0.15):
    """
    Split a tf.data.Dataset into train, validation, and test sets.

    Args:
        dataset: tf.data.Dataset object
        dataset_size: Total number of elements in the dataset (if known)
        train_split: Proportion of training data
        val_split: Proportion of validation data
        test_split: Proportion of test data

    Returns:
        train_dataset, val_dataset, test_dataset
    """
    if dataset_size is None:
        dataset_size = len(dataset)

    train_size = int(train_split * dataset_size)
    val_size = int(val_split * dataset_size)
    test_size = int(test_split * dataset_size)

    train_dataset = dataset.take(train_size)
    val_dataset = dataset.skip(train_size).take(val_size)
    test_dataset = dataset.skip(train_size + val_size).take(test_size)

    return train_dataset, val_dataset, test_dataset


def train_model_with_arrays():
    """
    Train model using tf.data.Dataset streaming (previously array-based)
    Best for when you have a unified dataset directory and want to stream data
    """
    print("\n" + "="*80)
    print("TRAINING BRAIN TUMOR DETECTION MODEL WITH TF.DATA STREAMING")
    print("="*80 + "\n")
    
    # Set random seeds
    set_seeds()
    
    # Load dataset
    print("Loading dataset from directory...")
    # Try to load from a unified 'all' directory if it exists (optional structure)
    data_dir = os.path.join(config.DATA_DIR, 'all')
    
    if not os.path.exists(data_dir):
        print(f"Note: Optional unified data directory {data_dir} not found.")
        print("This is expected if using train/val/test split structure.")
        print("Switching to generator-based training (recommended)...")
        return train_model_with_generators()
    
    # This now returns a tf.data.Dataset
    full_dataset = load_dataset_from_directory(data_dir, batch_size=config.BATCH_SIZE)
    
    if full_dataset is None:
         print("No images found or directory does not exist! Please check your data directory.")
         return None

    # Need to unbatch to split, or rely on batch count
    # But wait, load_dataset_from_directory returns batched dataset.
    # To split correctly by number of images we might want to load unbatched first?
    # Or just count batches.

    # Let's count batches
    # Note: cardinality might be unknown if infinite, but image_dataset_from_directory is finite.
    try:
        total_batches = tf.data.experimental.cardinality(full_dataset).numpy()
    except:
        total_batches = len(list(full_dataset))

    print(f"Total batches: {total_batches}")
    
    # Split dataset
    print("\nSplitting dataset...")
    train_dataset, val_dataset, test_dataset = split_tf_dataset(
        full_dataset,
        dataset_size=total_batches,
        train_split=1.0 - config.VALIDATION_SPLIT - config.TEST_SPLIT,
        val_split=config.VALIDATION_SPLIT,
        test_split=config.TEST_SPLIT
    )
    
    # Apply augmentations to training set
    train_dataset = train_dataset.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)

    # Prefetch for performance
    train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
    val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

    # One-hot encoding of labels is needed if using categorical_crossentropy
    # The image_dataset_from_directory with label_mode='int' returns integer labels (sparse)
    # The original code used 'categorical' crossentropy which expects one-hot.
    # We should update compile_model to use sparse_categorical_crossentropy OR one-hot encode here.
    # Let's one-hot encode here to match original model expectation.

    def one_hot_encode(image, label):
        label = tf.one_hot(label, config.NUM_CLASSES)
        return image, label

    train_dataset = train_dataset.map(one_hot_encode, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.map(one_hot_encode, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset = test_dataset.map(one_hot_encode, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Create model
    print("\nCreating model...")
    model = create_cnn_model()
    model = compile_model(model)
    get_model_summary(model)
    
    # Create callbacks
    callbacks = create_callbacks()
    
    # Train model
    print("\nStarting training...")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}\n")
    
    start_time = datetime.now()
    
    history = model.fit(
        train_dataset,
        epochs=config.EPOCHS,
        validation_data=val_dataset,
        callbacks=callbacks,
        verbose=1
    )
    
    end_time = datetime.now()
    training_time = end_time - start_time
    
    print(f"\nTraining completed in {training_time}")
    print(f"Model saved to {config.MODEL_PATH}")
    
    return history, model


def save_training_history(history, filepath=None):
    """
    Save training history to file
    
    Args:
        history: Keras History object
        filepath: Path to save the history
    """
    if filepath is None:
        filepath = os.path.join(config.RESULTS_DIR, 'training_history.npy')
    
    np.save(filepath, history.history)
    print(f"\nTraining history saved to {filepath}")


def main():
    """Main training function"""
    
    # Check TensorFlow GPU availability
    print("TensorFlow version:", tf.__version__)
    print("GPU available:", tf.config.list_physical_devices('GPU'))
    print()
    
    # Train model
    # Try generator-based training first (most common setup)
    result = train_model_with_generators()
    
    if result is None:
        print("\nGenerator-based training failed. Trying array-based training...")
        result = train_model_with_arrays()
    
    if result is not None:
        history, model = result
        
        # Save training history
        save_training_history(history)
        
        # Print final metrics
        print("\n" + "="*80)
        print("TRAINING COMPLETE")
        print("="*80)
        
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        final_train_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        
        print(f"\nFinal Training Accuracy: {final_train_acc:.4f}")
        print(f"Final Validation Accuracy: {final_val_acc:.4f}")
        print(f"Final Training Loss: {final_train_loss:.4f}")
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        
        print("\nNext steps:")
        print("1. Run evaluate.py to evaluate the model on test set")
        print("2. Run predict.py to make predictions on new images")
        print("3. Check results/ directory for training visualizations")
        
    else:
        print("\nTraining failed! Please check your data setup and try again.")


if __name__ == "__main__":
    main()
