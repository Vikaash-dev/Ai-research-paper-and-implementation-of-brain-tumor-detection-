"""
Separable Self-Attention for MobileViT-v2
Implements the linear complexity O(N) attention mechanism described in the MobileViT-v2 paper.

Reference:
Mehta, S., & Rastegari, M. (2022). MobileViT-v2: Efficient Separable Self-attention for Mobile Vision Transformers.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class SeparableSelfAttention(layers.Layer):
    """
    Separable Self-Attention Layer (Linear Complexity).

    Instead of the O(N^2) cost of standard Multi-Head Attention, this layer
    computes attention with O(N) complexity using a latent token approach.

    Process:
    1. Input x [B, N, d]
    2. Project to Input (I), Key (K), Value (V)
    3. Compute Context Scores (cs) from I
    4. Compute Context Vector (cv) as weighted sum of V using cs
    5. Fuse information back to tokens
    """

    def __init__(
        self,
        embed_dim: int,
        key_dim: int = 32,
        dropout_rate: float = 0.0,
        **kwargs
    ):
        """
        Initialize Separable Self-Attention.

        Args:
            embed_dim: Total embedding dimension
            key_dim: Dimension of the key/latent space (d in paper)
            dropout_rate: Dropout probability
        """
        super(SeparableSelfAttention, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        """Build layer weights."""
        # Input projection (I branch)
        # Maps input to scalar scores for each latent dimension
        self.query_proj = layers.Dense(1, name='query_proj')

        # Key projection (K branch)
        # Maps input to latent key space
        self.key_proj = layers.Dense(self.key_dim, name='key_proj')

        # Value projection (V branch)
        # Maps input to value space
        self.value_proj = layers.Dense(self.key_dim, name='value_proj')

        # Output projection
        # Maps fused context back to embedding dimension
        self.output_proj = layers.Dense(self.embed_dim, name='output_proj')

        if self.dropout_rate > 0:
            self.dropout = layers.Dropout(self.dropout_rate)

        super(SeparableSelfAttention, self).build(input_shape)

    def call(self, inputs, training=None):
        """
        Forward pass.

        Args:
            inputs: Tensor of shape [Batch, Tokens, Dim] or [Batch, H, W, Dim]

        Returns:
            Tensor of same shape as inputs
        """
        input_shape = tf.shape(inputs)
        batch_size = input_shape[0]

        # Handle spatial inputs (H, W) -> flattened tokens (N)
        if len(inputs.shape) == 4:
            h, w = input_shape[1], input_shape[2]
            c = inputs.shape[3]
            # Flatten: [B, H, W, C] -> [B, H*W, C]
            x = tf.reshape(inputs, [batch_size, h * w, c])
        else:
            x = inputs

        # 1. Project Input (I) -> Context Scores
        # [B, N, 1]
        context_scores = self.query_proj(x)
        context_scores = tf.nn.softmax(context_scores, axis=1)

        # 2. Project Key (K)
        # [B, N, d]
        keys = self.key_proj(x)

        # 3. Project Value (V)
        # [B, N, d]
        values = self.value_proj(x)

        # 4. Compute Context Vector (cv)
        # Global context aggregation: weighted sum of Values based on Scores
        # This is the "Latent Token" representation
        # [B, 1, d] = sum([B, N, 1] * [B, N, d], axis=1)
        context_vector = tf.matmul(context_scores, values, transpose_a=True)

        # 5. Fusion
        # In the paper, the context vector is fused with Keys
        # We use a simplified broadcasting + projection approach

        # Broadcast context vector back to all tokens
        # [B, N, d]
        fused = keys * context_vector

        # 6. Output projection
        # [B, N, embed_dim]
        output = self.output_proj(fused)

        if self.dropout_rate > 0:
            output = self.dropout(output, training=training)

        # Reshape back if input was spatial
        if len(inputs.shape) == 4:
            output = tf.reshape(output, [batch_size, h, w, self.embed_dim])

        return output

    def get_config(self):
        config = {
            'embed_dim': self.embed_dim,
            'key_dim': self.key_dim,
            'dropout_rate': self.dropout_rate
        }
        base_config = super(SeparableSelfAttention, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


if __name__ == "__main__":
    # Unit Test
    print("Testing Separable Self-Attention...")

    # 1. Spatial Input Test
    spatial_input = tf.random.normal([2, 14, 14, 512])
    ssa_spatial = SeparableSelfAttention(embed_dim=512, key_dim=64)
    out_spatial = ssa_spatial(spatial_input)

    print(f"Spatial Input: {spatial_input.shape}")
    print(f"Spatial Output: {out_spatial.shape}")
    assert out_spatial.shape == spatial_input.shape

    # 2. Token Input Test
    token_input = tf.random.normal([2, 196, 512])
    ssa_token = SeparableSelfAttention(embed_dim=512, key_dim=64)
    out_token = ssa_token(token_input)

    print(f"Token Input: {token_input.shape}")
    print(f"Token Output: {out_token.shape}")
    assert out_token.shape == token_input.shape

    print("✓ Separable Self-Attention tests passed!")
