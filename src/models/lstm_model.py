"""
FASE 2: Model LSTM untuk SQL Injection Detection
Implementasi arsitektur LSTM dengan character-level input
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import pickle
import os


class LSTMSQLInjectionDetector:
    """
    Model LSTM untuk deteksi SQL Injection
    """
    
    def __init__(self, vocab_size, max_length, embedding_dim=128, 
                 lstm_units=128, dropout_rate=0.3):
        """
        Args:
            vocab_size: Ukuran vocabulary (jumlah karakter unik)
            max_length: Panjang maksimum sequence
            embedding_dim: Dimensi embedding layer
            lstm_units: Jumlah unit LSTM
            dropout_rate: Dropout rate untuk regularisasi
        """
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Membangun arsitektur model LSTM
        
        Arsitektur:
        1. Embedding Layer: Memetakan karakter ke vektor
        2. LSTM Layer(s): Mempelajari pola sequential
        3. Dropout Layer: Mencegah overfitting
        4. Dense Layer: Output klasifikasi biner
        """
        print("\nBuilding LSTM Model...")
        print("="*50)
        
        model = models.Sequential([
            # Embedding Layer
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                input_length=self.max_length,
                name='embedding'
            ),
            
            # First LSTM Layer dengan return_sequences=True
            layers.LSTM(
                units=self.lstm_units,
                return_sequences=True,
                name='lstm_1'
            ),
            layers.Dropout(self.dropout_rate, name='dropout_1'),
            
            # Second LSTM Layer
            layers.LSTM(
                units=self.lstm_units // 2,
                return_sequences=False,
                name='lstm_2'
            ),
            layers.Dropout(self.dropout_rate, name='dropout_2'),
            
            # Dense Layers
            layers.Dense(64, activation='relu', name='dense_1'),
            layers.Dropout(self.dropout_rate / 2, name='dropout_3'),
            
            # Output Layer (Binary Classification)
            layers.Dense(1, activation='sigmoid', name='output')
        ])
        
        self.model = model
        
        # Print model summary
        print("\nModel Architecture:")
        self.model.summary()
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile model dengan optimizer dan loss function
        
        Args:
            learning_rate: Learning rate untuk optimizer
        """
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        print("\nModel compiled successfully!")
        print(f"Optimizer: Adam (lr={learning_rate})")
        print(f"Loss: Binary Crossentropy")
        
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=50, batch_size=32, save_path='../../saved_models/lstm_model.h5'):
        """
        Training model LSTM
        
        Args:
            X_train: Training data
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            epochs: Jumlah epoch
            batch_size: Batch size
            save_path: Path untuk menyimpan model terbaik
        
        Returns:
            history: Training history
        """
        print("\n" + "="*50)
        print("TRAINING LSTM MODEL")
        print("="*50)
        
        # Callbacks
        callbacks = [
            # Early Stopping
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model Checkpoint
            ModelCheckpoint(
                filepath=save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce Learning Rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Training
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n" + "="*50)
        print("TRAINING COMPLETED!")
        print("="*50)
        
        return self.history
    
    def evaluate(self, X_test, y_test, batch_size=32):
        """
        Evaluasi model pada test set
        
        Args:
            X_test: Test data
            y_test: Test labels
            batch_size: Batch size
        
        Returns:
            results: Dictionary dengan hasil evaluasi
        """
        print("\n" + "="*50)
        print("EVALUATING LSTM MODEL")
        print("="*50)
        
        results = self.model.evaluate(
            X_test, y_test,
            batch_size=batch_size,
            verbose=1
        )
        
        # Format results
        results_dict = {
            'loss': results[0],
            'accuracy': results[1],
            'precision': results[2],
            'recall': results[3],
            'auc': results[4]
        }
        
        # Calculate F1-Score
        precision = results_dict['precision']
        recall = results_dict['recall']
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        results_dict['f1_score'] = f1_score
        
        print("\nTest Results:")
        print(f"  Loss: {results_dict['loss']:.4f}")
        print(f"  Accuracy: {results_dict['accuracy']:.4f}")
        print(f"  Precision: {results_dict['precision']:.4f}")
        print(f"  Recall: {results_dict['recall']:.4f}")
        print(f"  F1-Score: {results_dict['f1_score']:.4f}")
        print(f"  AUC: {results_dict['auc']:.4f}")
        
        return results_dict
    
    def predict(self, X, batch_size=32):
        """
        Prediksi pada data baru
        
        Args:
            X: Input data
            batch_size: Batch size
        
        Returns:
            predictions: Array of predictions (0 or 1)
        """
        probabilities = self.model.predict(X, batch_size=batch_size, verbose=0)
        predictions = (probabilities > 0.5).astype(int).flatten()
        
        return predictions
    
    def save_model(self, filepath):
        """
        Save model ke file
        """
        self.model.save(filepath)
        print(f"\nModel saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load model dari file
        """
        self.model = keras.models.load_model(filepath)
        print(f"\nModel loaded from {filepath}")
    
    def get_model_info(self):
        """
        Mendapatkan informasi model (untuk paper)
        """
        total_params = self.model.count_params()
        
        info = {
            'architecture': 'LSTM',
            'vocab_size': self.vocab_size,
            'max_length': self.max_length,
            'embedding_dim': self.embedding_dim,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'total_parameters': total_params
        }
        
        return info


def main():
    """
    Main function untuk testing model LSTM
    """
    import numpy as np
    
    # Load preprocessor untuk mendapatkan vocab_size dan max_length
    PREPROCESSOR_PATH = "../../data/processed/preprocessor.pkl"
    
    with open(PREPROCESSOR_PATH, 'rb') as f:
        preprocessor_data = pickle.load(f)
    
    vocab_size = preprocessor_data['vocab_size']
    max_length = preprocessor_data['max_length']
    
    print(f"\nVocabulary size: {vocab_size}")
    print(f"Max length: {max_length}")
    
    # Build model
    lstm_detector = LSTMSQLInjectionDetector(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=128,
        lstm_units=128,
        dropout_rate=0.3
    )
    
    lstm_detector.build_model()
    lstm_detector.compile_model(learning_rate=0.001)
    
    # Model info
    info = lstm_detector.get_model_info()
    print("\n" + "="*50)
    print("MODEL INFORMATION")
    print("="*50)
    for key, value in info.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
