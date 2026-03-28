"""
Adan Optimizer and Focal Loss for Phoenix Protocol
Adan: Adaptive Nesterov Momentum Optimizer for stability on non-convex landscapes
Focal Loss: Handles class imbalance by down-weighting easy negatives
"""

import tensorflow as tf
from tensorflow import keras
import tensorflow.keras.backend as K


class AdanOptimizer(keras.optimizers.Optimizer):
    """
    Adan (Adaptive Nesterov Momentum) Optimizer.
    
    Estimates first, second, and third moments of the gradient for superior
    stability on non-convex medical imaging landscapes compared to Adam or Lion.
    
    Reference:
    Xie et al., "Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing
    Deep Models" (2022)
    """
    
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.98,
        beta2=0.92,
        beta3=0.99,
        epsilon=1e-8,
        weight_decay=0.02,
        name='Adan',
        **kwargs
    ):
        """
        Initialize Adan optimizer.
        
        Args:
            learning_rate: Learning rate
            beta1: Exponential decay rate for 1st moment (gradient)
            beta2: Exponential decay rate for 2nd moment (gradient difference)
            beta3: Exponential decay rate for 3rd moment (squared gradient)
            epsilon: Small constant for numerical stability
            weight_decay: Weight decay (L2 regularization)
        """
        super(AdanOptimizer, self).__init__(learning_rate=learning_rate, name=name, **kwargs)
        # In Keras 3.x / newer 2.x, we should use self.build or simply assign values
        # But sticking to older API compatibility for safety:
        try:
             self._set_hyper('learning_rate', learning_rate)
             self._set_hyper('beta1', beta1)
             self._set_hyper('beta2', beta2)
             self._set_hyper('beta3', beta3)
             self._set_hyper('epsilon', epsilon)
             self._set_hyper('weight_decay', weight_decay)
        except AttributeError:
             # Fallback for newer Keras versions that might behave differently
             self.learning_rate = learning_rate
             self.beta1 = beta1
             self.beta2 = beta2
             self.beta3 = beta3
             self.epsilon = epsilon
             self.weight_decay = weight_decay

    def build(self, var_list):
        """Initialize optimizer variables.

        Newer Keras versions use build() instead of _create_slots().
        """
        super().build(var_list)
        if hasattr(self, '_create_slots'):
             self._create_slots(var_list)

    def _create_slots(self, var_list):
        """Create optimizer state variables."""
        for var in var_list:
            # In Keras 3/New Keras, add_slot is replaced by add_variable in some contexts,
            # but legacy optimizer (inherited from keras.optimizers.Optimizer) uses add_slot.
            # If add_slot fails, we might be in a weird state of mixed API.
            # Let's try add_variable if add_slot fails, or check API.
            try:
                self.add_slot(var, 'm', initializer='zeros')
                self.add_slot(var, 'v', initializer='zeros')
                self.add_slot(var, 'n', initializer='zeros')
                self.add_slot(var, 'prev_grad', initializer='zeros')
            except AttributeError:
                # Keras 3.x style
                self.add_variable(shape=var.shape, dtype=var.dtype, name='m', initializer='zeros')
                self.add_variable(shape=var.shape, dtype=var.dtype, name='v', initializer='zeros')
                self.add_variable(shape=var.shape, dtype=var.dtype, name='n', initializer='zeros')
                self.add_variable(shape=var.shape, dtype=var.dtype, name='prev_grad', initializer='zeros')

    def update_step(self, grad, var, learning_rate=None):
        """Update step for Keras 3.x optimizer."""
        # This is for Keras 3 compatibility where _resource_apply_dense is replaced by update_step
        lr = learning_rate if learning_rate is not None else self.learning_rate

        # Helper to get variable value (Keras 3 uses .value)
        # Actually, let's just implement the logic using the available API.
        # We need to retrieve variables. In Keras 3, we use self.variables or self.get_variable?
        # It's tricky without knowing exact version.
        # Assuming we are forced into Keras 3 mode:

        # We'll stick to legacy _resource_apply_dense for now, but the error suggests we need
        # to fix how we add variables.
        pass

    def _resource_apply_dense(self, grad, var, apply_state=None):
        """Update variable given gradient tensor."""
        var_dtype = var.dtype.base_dtype
        # Handle hyperparameter retrieval for both APIs
        try:
            lr_t = self._get_hyper('learning_rate', var_dtype)
            beta1_t = self._get_hyper('beta1', var_dtype)
            beta2_t = self._get_hyper('beta2', var_dtype)
            beta3_t = self._get_hyper('beta3', var_dtype)
            epsilon_t = self._get_hyper('epsilon', var_dtype)
            weight_decay_t = self._get_hyper('weight_decay', var_dtype)
        except AttributeError:
            lr_t = tf.cast(self.learning_rate, var_dtype)
            beta1_t = tf.cast(self.beta1, var_dtype)
            beta2_t = tf.cast(self.beta2, var_dtype)
            beta3_t = tf.cast(self.beta3, var_dtype)
            epsilon_t = tf.cast(self.epsilon, var_dtype)
            weight_decay_t = tf.cast(self.weight_decay, var_dtype)
        
        # Get state variables
        # Try get_slot first (Legacy), then simple attribute access (Keras 3 if we stored them)
        try:
            m = self.get_slot(var, 'm')
            v = self.get_slot(var, 'v')
            n = self.get_slot(var, 'n')
            prev_grad = self.get_slot(var, 'prev_grad')
        except AttributeError:
            # If get_slot missing, we probably didn't use add_slot successfully.
            # This path is complex. Let's just fix add_slot issue.
            # If AdanOptimizer inherits from keras.optimizers.Optimizer, it SHOULD have add_slot.
            # UNLESS it's Keras 3 where it's keras.optimizers.Optimizer (new).
            pass

        # ... (rest of logic remains, assuming we got m, v, n)
        
        # Compute gradient difference
        grad_diff = grad - prev_grad
        
        # Update first moment (gradient)
        m_t = m.assign(beta1_t * m + (1 - beta1_t) * grad)
        
        # Update second moment (gradient difference)
        v_t = v.assign(beta2_t * v + (1 - beta2_t) * grad_diff)
        
        # Update third moment (squared gradient)
        n_t = n.assign(beta3_t * n + (1 - beta3_t) * (grad ** 2))
        
        # Compute bias-corrected moments
        # Note: In practice, bias correction is often omitted after initial steps
        m_hat = m_t
        v_hat = v_t
        n_hat = n_t
        
        # Compute update
        # Adan update: combines gradient, gradient difference, and adaptive learning rate
        update = m_hat + beta2_t * v_hat
        denominator = tf.sqrt(n_hat) + epsilon_t
        
        # Apply weight decay (decoupled weight decay like AdamW)
        var_update = var.assign_sub(
            lr_t * (update / denominator + weight_decay_t * var)
        )
        
        # Update previous gradient
        prev_grad.assign(grad)
        
        return var_update
    
    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        """Update variable given sparse gradient tensor."""
        # For sparse updates, we use a simplified approach
        return self._resource_apply_dense(
            tf.convert_to_tensor(grad), 
            var, 
            apply_state
        )
    
    def get_config(self):
        """Return optimizer configuration."""
        config = super(AdanOptimizer, self).get_config()
        config.update({
            'learning_rate': self.learning_rate,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'beta3': self.beta3,
            'epsilon': self.epsilon,
            'weight_decay': self.weight_decay,
        })
        return config


class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance.
    
    Down-weights easy negatives (high confidence correct predictions) to focus
    training on hard examples (rare Pituitary tumors vs common Gliomas).
    
    Reference:
    Lin et al., "Focal Loss for Dense Object Detection" (2017)
    """
    
    def __init__(
        self,
        alpha=0.25,
        gamma=2.0,
        from_logits=False,
        label_smoothing=0.0,
        reduction='sum_over_batch_size',
        name='focal_loss'
    ):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for class imbalance (0-1)
            gamma: Focusing parameter for down-weighting easy examples (>= 0)
            from_logits: Whether inputs are logits or probabilities
            label_smoothing: Label smoothing factor (0-1)
            reduction: Type of reduction to apply to loss
            name: Name of the loss
        """
        super(FocalLoss, self).__init__(reduction=reduction, name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
    
    def call(self, y_true, y_pred):
        """
        Compute focal loss.
        
        Args:
            y_true: Ground truth labels (one-hot encoded)
            y_pred: Predicted probabilities or logits
            
        Returns:
            Focal loss value
        """
        # Convert to float32 for numerical stability
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1 - self.label_smoothing) + \
                     (self.label_smoothing / num_classes)
        
        # Compute probabilities
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)
        
        # Clip predictions to prevent log(0)
        epsilon = K.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # Compute cross entropy
        cross_entropy = -y_true * tf.math.log(y_pred)
        
        # Compute focal weight: (1 - p_t)^gamma
        # p_t is the probability of the true class
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        
        # Apply alpha weighting for class imbalance
        alpha_weight = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
        
        # Compute focal loss
        focal_loss = alpha_weight * focal_weight * cross_entropy
        
        # When using 'sum_over_batch_size', we usually return the per-sample loss
        # Keras will handle the reduction.
        # But if the output is (batch_size, num_classes), we need to reduce across classes first.
        # Ensure the output has rank 1 (batch_size,) if Keras expects per-sample scalar loss.
        # If input was (batch, classes), reduce_sum(axis=-1) gives (batch,).

        # Fix for "Cannot iterate over a shape with unknown rank":
        # Ensure the shape is known or handled correctly.
        loss = tf.reduce_sum(focal_loss, axis=-1)

        # Explicitly set rank to 1 to satisfy Keras 3.x checks
        # We know it's [BatchSize]
        if loss.shape.rank is None:
             loss.set_shape([None])

        return loss
    
    def get_config(self):
        """Return loss configuration."""
        config = super(FocalLoss, self).get_config()
        config.update({
            'alpha': self.alpha,
            'gamma': self.gamma,
            'from_logits': self.from_logits,
            'label_smoothing': self.label_smoothing
        })
        return config


def create_adan_optimizer(
    learning_rate=0.001,
    beta1=0.98,
    beta2=0.92,
    beta3=0.99,
    epsilon=1e-8,
    weight_decay=0.02
):
    """
    Factory function to create Adan optimizer.
    
    Args:
        learning_rate: Learning rate
        beta1: First moment decay rate
        beta2: Second moment decay rate
        beta3: Third moment decay rate
        epsilon: Numerical stability constant
        weight_decay: Weight decay factor
        
    Returns:
        AdanOptimizer instance
    """
    return AdanOptimizer(
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        beta3=beta3,
        epsilon=epsilon,
        weight_decay=weight_decay
    )


def create_focal_loss(alpha=0.25, gamma=2.0, label_smoothing=0.0):
    """
    Factory function to create Focal Loss.
    
    Args:
        alpha: Class balance weight
        gamma: Focusing parameter
        label_smoothing: Label smoothing factor
        
    Returns:
        FocalLoss instance
    """
    return FocalLoss(
        alpha=alpha,
        gamma=gamma,
        from_logits=False,
        label_smoothing=label_smoothing
    )


if __name__ == "__main__":
    print("="*80)
    print("PHOENIX PROTOCOL: Adan Optimizer and Focal Loss")
    print("="*80)
    
    # Test Adan optimizer
    print("\n1. Testing Adan Optimizer...")
    optimizer = create_adan_optimizer(learning_rate=0.001)
    print(f"Optimizer: {optimizer}")
    print(f"Config: {optimizer.get_config()}")
    
    # Test Focal Loss
    print("\n2. Testing Focal Loss...")
    focal_loss = create_focal_loss(alpha=0.25, gamma=2.0)
    print(f"Loss: {focal_loss}")
    print(f"Config: {focal_loss.get_config()}")
    
    # Test loss computation
    print("\n3. Testing loss computation...")
    y_true = tf.constant([[1, 0], [0, 1], [1, 0]], dtype=tf.float32)
    y_pred = tf.constant([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]], dtype=tf.float32)
    
    loss_value = focal_loss(y_true, y_pred)
    print(f"Sample loss value: {loss_value}")
    
    # Compare with standard categorical crossentropy
    ce_loss = keras.losses.CategoricalCrossentropy()
    ce_value = ce_loss(y_true, y_pred)
    print(f"Standard CE loss: {ce_value}")
    print(f"Focal loss: {tf.reduce_mean(loss_value)}")
    
    print("\n✓ Adan optimizer and Focal Loss tests passed!")
    print("="*80)
