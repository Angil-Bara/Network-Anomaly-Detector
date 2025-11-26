"""
Deep Autoencoder Implementation for Anomaly Detection
Includes vanilla, sparse, and variational autoencoders
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc

# TensorFlow/Keras imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model, regularizers
    import tensorflow.keras.losses as losses
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("⚠ TensorFlow not installed. Install with: pip install tensorflow")
    TENSORFLOW_AVAILABLE = False


class AnomalyAutoencoder:
    """
    Autoencoder-based anomaly detection
    """
    
    def __init__(self, input_dim, encoding_dim=32, 
                 architecture='deep', random_state=42):
        """
        Args:
            input_dim: Number of input features
            encoding_dim: Size of bottleneck layer
            architecture: 'shallow', 'deep', 'sparse', or 'variational'
            random_state: Random seed
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow required for Autoencoder")
        
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.architecture = architecture
        self.random_state = random_state
        
        # Set seeds
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
        self.model = None
        self.encoder = None
        self.history = None
        self.threshold = None
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Build autoencoder architecture"""
        if self.architecture == 'shallow':
            self.model = self._build_shallow()
        elif self.architecture == 'deep':
            self.model = self._build_deep()
        elif self.architecture == 'sparse':
            self.model = self._build_sparse()
        elif self.architecture == 'variational':
            self.model = self._build_variational()
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
    
    def _build_shallow(self):
        """Shallow autoencoder (3 layers)"""
        # Input
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        encoded = layers.Dense(self.encoding_dim, activation='relu', 
                              name='encoder')(input_layer)
        
        # Decoder
        decoded = layers.Dense(self.input_dim, activation='linear',
                              name='decoder')(encoded)
        
        # Model
        autoencoder = Model(input_layer, decoded, name='shallow_autoencoder')
        autoencoder.compile(optimizer='adam', loss='mse')
        
        print(f"✓ Built shallow autoencoder: {self.input_dim} → {self.encoding_dim} → {self.input_dim}")
        
        return autoencoder
    
    def _build_deep(self):
        """Deep autoencoder (5-7 layers)"""
        # Calculate intermediate dimensions
        dim1 = self.input_dim // 2
        dim2 = self.input_dim // 4
        
        # Input
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder
        x = layers.Dense(dim1, activation='relu')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(dim2, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        encoded = layers.Dense(self.encoding_dim, activation='relu', 
                              name='bottleneck')(x)
        
        # Decoder
        x = layers.Dense(dim2, activation='relu')(encoded)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(dim1, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        decoded = layers.Dense(self.input_dim, activation='linear')(x)
        
        # Model
        autoencoder = Model(input_layer, decoded, name='deep_autoencoder')
        autoencoder.compile(optimizer='adam', loss='mse')
        
        # Create encoder model for extracting features
        self.encoder = Model(input_layer, encoded, name='encoder')
        
        print(f"✓ Built deep autoencoder: {self.input_dim} → {dim1} → {dim2} → {self.encoding_dim}")
        
        return autoencoder
    
    def _build_sparse(self):
        """Sparse autoencoder with L1 regularization"""
        # Calculate intermediate dimension
        dim1 = self.input_dim // 2
        
        # Input
        input_layer = layers.Input(shape=(self.input_dim,))
        
        # Encoder with L1 regularization
        x = layers.Dense(dim1, activation='relu',
                        activity_regularizer=regularizers.l1(1e-5))(input_layer)
        encoded = layers.Dense(self.encoding_dim, activation='relu',
                              activity_regularizer=regularizers.l1(1e-4),
                              name='sparse_encoding')(x)
        
        # Decoder
        x = layers.Dense(dim1, activation='relu')(encoded)
        decoded = layers.Dense(self.input_dim, activation='linear')(x)
        
        # Model
        autoencoder = Model(input_layer, decoded, name='sparse_autoencoder')
        autoencoder.compile(optimizer='adam', loss='mse')
        
        print(f"✓ Built sparse autoencoder with L1 regularization")
        
        return autoencoder
    
    def _build_variational(self):
        """Variational autoencoder (VAE)"""
        # Sampling layer
        class Sampling(layers.Layer):
            def call(self, inputs):
                z_mean, z_log_var = inputs
                batch = tf.shape(z_mean)[0]
                dim = tf.shape(z_mean)[1]
                epsilon = tf.random.normal(shape=(batch, dim))
                return z_mean + tf.exp(0.5 * z_log_var) * epsilon
        
        # Encoder
        input_layer = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(self.input_dim // 2, activation='relu')(input_layer)
        x = layers.Dense(self.input_dim // 4, activation='relu')(x)
        
        z_mean = layers.Dense(self.encoding_dim, name='z_mean')(x)
        z_log_var = layers.Dense(self.encoding_dim, name='z_log_var')(x)
        z = Sampling()([z_mean, z_log_var])
        
        # Decoder
        x = layers.Dense(self.input_dim // 4, activation='relu')(z)
        x = layers.Dense(self.input_dim // 2, activation='relu')(x)
        decoded = layers.Dense(self.input_dim, activation='linear')(x)
        
        # VAE model
        vae = Model(input_layer, decoded, name='vae')
        
        # Custom loss with KL divergence
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.mse(input_layer, decoded), axis=1
            )
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        vae_loss = reconstruction_loss + kl_loss
        vae.add_loss(vae_loss)
        vae.compile(optimizer='adam')
        
        print(f"✓ Built variational autoencoder")
        
        return vae
    
    def fit(self, X_train, X_val=None, epochs=100, batch_size=256, 
            verbose=1, patience=10):
        """
        Train the autoencoder
        
        Args:
            X_train: Training data (normal traffic only for best results)
            X_val: Validation data (optional)
            epochs: Maximum number of epochs
            batch_size: Batch size
            verbose: Verbosity (0, 1, or 2)
            patience: Early stopping patience
        """
        print(f"\n{'='*70}")
        print(f"TRAINING {self.architecture.upper()} AUTOENCODER")
        print(f"{'='*70}")
        print(f"Input dimension: {self.input_dim}")
        print(f"Encoding dimension: {self.encoding_dim}")
        print(f"Training samples: {len(X_train):,}")
        if X_val is not None:
            print(f"Validation samples: {len(X_val):,}")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train
        validation_data = (X_val, X_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
        
        print(f"\n✓ Training completed")
        print(f"  Final loss: {self.history.history['loss'][-1]:.6f}")
        if X_val is not None:
            print(f"  Final val_loss: {self.history.history['val_loss'][-1]:.6f}")
        
        return self.history
    
    def calculate_reconstruction_error(self, X):
        """Calculate reconstruction error (anomaly score)"""
        predictions = self.model.predict(X, verbose=0)
        mse = np.mean(np.square(X - predictions), axis=1)
        return mse
    
    def set_threshold(self, X_normal, percentile=95):
        """
        Set anomaly threshold based on normal data
        
        Args:
            X_normal: Normal traffic samples
            percentile: Percentile of reconstruction errors to use as threshold
        """
        errors = self.calculate_reconstruction_error(X_normal)
        self.threshold = np.percentile(errors, percentile)
        
        print(f"\n✓ Threshold set at {percentile}th percentile: {self.threshold:.6f}")
        print(f"  Mean error: {errors.mean():.6f}")
        print(f"  Std error: {errors.std():.6f}")
        
        return self.threshold
    
    def predict(self, X, threshold=None):
        """
        Predict anomalies
        
        Args:
            X: Input data
            threshold: Custom threshold (uses self.threshold if None)
        
        Returns:
            predictions: Binary predictions (0=normal, 1=anomaly)
            errors: Reconstruction errors
        """
        if threshold is None:
            threshold = self.threshold
        
        if threshold is None:
            raise ValueError("Threshold not set. Call set_threshold() first or provide threshold.")
        
        errors = self.calculate_reconstruction_error(X)
        predictions = (errors > threshold).astype(int)
        
        return predictions, errors
    
    def evaluate(self, X_test, y_test, threshold=None):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test labels (0=normal, 1=anomaly)
            threshold: Custom threshold
        
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        predictions, errors = self.predict(X_test, threshold)
        
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        
        # Calculate FPR
        tn = ((predictions == 0) & (y_test == 0)).sum()
        fp = ((predictions == 1) & (y_test == 0)).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Calculate ROC-AUC
        fpr_curve, tpr_curve, _ = roc_curve(y_test, errors)
        roc_auc = auc(fpr_curve, tpr_curve)
        
        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr,
            'roc_auc': roc_auc,
            'mean_error_normal': errors[y_test == 0].mean() if (y_test == 0).any() else 0,
            'mean_error_anomaly': errors[y_test == 1].mean() if (y_test == 1).any() else 0
        }
        
        print(f"\n{'='*70}")
        print("AUTOENCODER EVALUATION RESULTS")
        print(f"{'='*70}")
        print(f"Precision:  {precision:.4f}")
        print(f"Recall:     {recall:.4f}")
        print(f"F1-Score:   {f1:.4f}")
        print(f"FPR:        {fpr:.4f}")
        print(f"ROC-AUC:    {roc_auc:.4f}")
        print(f"\nReconstruction Errors:")
        print(f"  Normal traffic:   {metrics['mean_error_normal']:.6f}")
        print(f"  Anomaly traffic:  {metrics['mean_error_anomaly']:.6f}")
        
        return metrics
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("⚠ No training history available")
            return
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        ax.plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        if 'val_loss' in self.history.history:
            ax.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title(f'{self.architecture.upper()} Autoencoder Training History', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_reconstruction_error_distribution(self, X_normal, X_anomaly):
        """Plot distribution of reconstruction errors"""
        errors_normal = self.calculate_reconstruction_error(X_normal)
        errors_anomaly = self.calculate_reconstruction_error(X_anomaly)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(errors_normal, bins=50, alpha=0.6, label='Normal Traffic', 
               color='blue', density=True)
        ax.hist(errors_anomaly, bins=50, alpha=0.6, label='Anomaly Traffic',
               color='red', density=True)
        
        if self.threshold:
            ax.axvline(self.threshold, color='green', linestyle='--', 
                      linewidth=2, label=f'Threshold ({self.threshold:.4f})')
        
        ax.set_xlabel('Reconstruction Error', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Reconstruction Error Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, X_test, y_test):
        """Plot ROC curve"""
        errors = self.calculate_reconstruction_error(X_test)
        
        fpr_curve, tpr_curve, thresholds = roc_curve(y_test, errors)
        roc_auc = auc(fpr_curve, tpr_curve)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr_curve, tpr_curve, linewidth=2, 
               label=f'ROC Curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve - Autoencoder Anomaly Detection', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath='autoencoder_model.h5'):
        """Save trained model"""
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Model loaded from {filepath}")


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def example_autoencoder_workflow(X_train_normal, X_val, y_val, X_test, y_test):
    """
    Complete autoencoder workflow
    
    Args:
        X_train_normal: Training data (ONLY normal traffic for best results)
        X_val: Validation data
        y_val: Validation labels
        X_test: Test data
        y_test: Test labels
    """
    print("\n" + "="*70)
    print("AUTOENCODER ANOMALY DETECTION WORKFLOW")
    print("="*70)
    
    input_dim = X_train_normal.shape[1]
    
    # Create autoencoder
    autoencoder = AnomalyAutoencoder(
        input_dim=input_dim,
        encoding_dim=32,
        architecture='deep'  # Try: 'shallow', 'deep', 'sparse', 'variational'
    )
    
    # Train on normal data only
    autoencoder.fit(
        X_train_normal,
        X_val=X_val[y_val == 0] if y_val is not None else None,  # Validate on normal only
        epochs=50,
        batch_size=256,
        patience=10
    )
    
    # Plot training history
    autoencoder.plot_training_history()
    
    # Set threshold based on validation normal data
    autoencoder.set_threshold(X_val[y_val == 0], percentile=95)
    
    # Evaluate on test set
    metrics = autoencoder.evaluate(X_test, y_test)
    
    # Visualize results
    autoencoder.plot_reconstruction_error_distribution(
        X_test[y_test == 0][:1000],  # Normal samples
        X_test[y_test == 1][:1000]   # Anomaly samples
    )
    
    autoencoder.plot_roc_curve(X_test, y_test)
    
    # Save model
    autoencoder.save_model('best_autoencoder.h5')
    
    return autoencoder, metrics


if __name__ == "__main__":
    print("Autoencoder Anomaly Detection Module")
    print("Import and use with your preprocessed data:")
    print()
    print("from autoencoder_anomaly import AnomalyAutoencoder")
    print("autoencoder = AnomalyAutoencoder(input_dim=77, encoding_dim=32)")
    print("autoencoder.fit(X_train_normal)")