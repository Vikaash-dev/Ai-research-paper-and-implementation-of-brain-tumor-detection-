"""
NeuroSnake-Spectral: The Research Hypothesis Model
Combines Dynamic Snake Convolutions (Local Deformable) with Spectral Gating (Global Frequency).
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from models.dynamic_snake_conv import SnakeConvBlock
from models.coordinate_attention import CoordinateAttentionBlock
from models.kan_layer import KANDense
from src.models.spectral_gating import SpectralGatingBlock
import config

class NeuroSnakeSpectralModel:

    @staticmethod
    def create_model(
        input_shape=(224, 224, 3),
        num_classes=4,
        dropout_rate=0.3
    ):
        inputs = layers.Input(shape=input_shape, name='input')

        # Stem
        x = layers.Conv2D(32, 3, strides=2, padding='same', name='stem_conv')(inputs) # 112x112
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

        # Stage 1: Snake (Local)
        x = SnakeConvBlock(64, kernel_size=3, dropout_rate=dropout_rate, name='snake1')(x)
        x = layers.MaxPooling2D(2, name='pool1')(x) # 56x56

        # Stage 2: Snake (Local)
        x = SnakeConvBlock(128, kernel_size=3, dropout_rate=dropout_rate, name='snake2')(x)
        x = layers.MaxPooling2D(2, name='pool2')(x) # 28x28

        # Stage 3: Spectral (Global mixing before deep features)
        # Replaces standard Snake or Attention here to capture global patterns
        # We process at 28x28.
        x = SpectralGatingBlock(channels=128, name='spectral_gating')(x)
        x = layers.BatchNormalization()(x) # Norm after spectral

        # Upsample channels
        x = layers.Conv2D(256, 1, padding='same')(x)
        x = layers.MaxPooling2D(2, name='pool3')(x) # 14x14

        # Stage 4: Snake (Refine features with global context)
        x = SnakeConvBlock(512, kernel_size=3, dropout_rate=dropout_rate, name='snake4')(x)
        x = layers.MaxPooling2D(2, name='pool4')(x) # 7x7

        # Head (NeuroKAN style)
        x = layers.GlobalAveragePooling2D()(x)

        # KAN Head
        x = KANDense(256, name='kan_fc1')(x)
        x = layers.Dropout(dropout_rate)(x)
        x = KANDense(128, name='kan_fc2')(x)

        outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name='NeuroSnake_Spectral')
        return model

def create_neurosnake_spectral(**kwargs):
    return NeuroSnakeSpectralModel.create_model(**kwargs)
