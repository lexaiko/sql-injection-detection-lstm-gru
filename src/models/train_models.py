"""
FASE 3: Training Script
Script untuk melatih kedua model (LSTM dan GRU) dengan konfigurasi yang sama
"""

import numpy as np
import pickle
import time
import json
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lstm_model import LSTMSQLInjectionDetector
from models.gru_model import GRUSQLInjectionDetector


def load_processed_data():
    """
    Load data yang sudah dipreprocess
    """
    PROCESSED_DATA_DIR = "../../data/processed"
    
    print("Loading processed data...")
    
    X_train = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_train.npy'))
    X_val = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_val.npy'))
    X_test = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_test.npy'))
    y_train = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_train.npy'))
    y_val = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_val.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_test.npy'))
    
    with open(os.path.join(PROCESSED_DATA_DIR, 'preprocessor.pkl'), 'rb') as f:
        preprocessor_data = pickle.load(f)
    
    print(f"\nData loaded successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor_data


def train_lstm_model(X_train, y_train, X_val, y_val, vocab_size, max_length,
                     epochs=50, batch_size=32):
    """
    Training model LSTM
    """
    print("\n" + "="*70)
    print("TRAINING LSTM MODEL")
    print("="*70)
    
    # Initialize model
    lstm_model = LSTMSQLInjectionDetector(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=128,
        lstm_units=128,
        dropout_rate=0.3
    )
    
    # Build and compile
    lstm_model.build_model()
    lstm_model.compile_model(learning_rate=0.001)
    
    # Training
    start_time = time.time()
    
    history = lstm_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        batch_size=batch_size,
        save_path='../../saved_models/lstm_best_model.h5'
    )
    
    training_time = time.time() - start_time
    
    print(f"\nLSTM Training completed in {training_time:.2f} seconds")
    
    return lstm_model, history, training_time


def train_gru_model(X_train, y_train, X_val, y_val, vocab_size, max_length,
                    epochs=50, batch_size=32):
    """
    Training model GRU
    """
    print("\n" + "="*70)
    print("TRAINING GRU MODEL")
    print("="*70)
    
    # Initialize model
    gru_model = GRUSQLInjectionDetector(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=128,
        gru_units=128,
        dropout_rate=0.3
    )
    
    # Build and compile
    gru_model.build_model()
    gru_model.compile_model(learning_rate=0.001)
    
    # Training
    start_time = time.time()
    
    history = gru_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        batch_size=batch_size,
        save_path='../../saved_models/gru_best_model.h5'
    )
    
    training_time = time.time() - start_time
    
    print(f"\nGRU Training completed in {training_time:.2f} seconds")
    
    return gru_model, history, training_time


def save_training_results(lstm_history, gru_history, lstm_time, gru_time):
    """
    Save hasil training untuk analisis
    """
    results = {
        'lstm': {
            'history': {
                'loss': [float(x) for x in lstm_history.history['loss']],
                'accuracy': [float(x) for x in lstm_history.history['accuracy']],
                'val_loss': [float(x) for x in lstm_history.history['val_loss']],
                'val_accuracy': [float(x) for x in lstm_history.history['val_accuracy']],
            },
            'training_time': float(lstm_time)
        },
        'gru': {
            'history': {
                'loss': [float(x) for x in gru_history.history['loss']],
                'accuracy': [float(x) for x in gru_history.history['accuracy']],
                'val_loss': [float(x) for x in gru_history.history['val_loss']],
                'val_accuracy': [float(x) for x in gru_history.history['val_accuracy']],
            },
            'training_time': float(gru_time)
        }
    }
    
    # Save to JSON
    results_path = '../../results/training_results.json'
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\nTraining results saved to {results_path}")


def main():
    """
    Main training pipeline
    """
    print("="*70)
    print("SQL INJECTION DETECTION - MODEL TRAINING")
    print("Comparative Study: LSTM vs GRU")
    print("="*70)
    
    # Hyperparameters (sama untuk kedua model)
    EPOCHS = 50
    BATCH_SIZE = 32
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor_data = load_processed_data()
    
    vocab_size = preprocessor_data['vocab_size']
    max_length = preprocessor_data['max_length']
    
    # Train LSTM
    lstm_model, lstm_history, lstm_training_time = train_lstm_model(
        X_train, y_train, X_val, y_val,
        vocab_size, max_length,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Train GRU
    gru_model, gru_history, gru_training_time = train_gru_model(
        X_train, y_train, X_val, y_val,
        vocab_size, max_length,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Save training results
    save_training_results(lstm_history, gru_history, 
                         lstm_training_time, gru_training_time)
    
    # Training Summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"\nLSTM Model:")
    print(f"  Training Time: {lstm_training_time:.2f} seconds")
    print(f"  Final Training Accuracy: {lstm_history.history['accuracy'][-1]:.4f}")
    print(f"  Final Validation Accuracy: {lstm_history.history['val_accuracy'][-1]:.4f}")
    
    print(f"\nGRU Model:")
    print(f"  Training Time: {gru_training_time:.2f} seconds")
    print(f"  Final Training Accuracy: {gru_history.history['accuracy'][-1]:.4f}")
    print(f"  Final Validation Accuracy: {gru_history.history['val_accuracy'][-1]:.4f}")
    
    print(f"\nTime Comparison:")
    if lstm_training_time > gru_training_time:
        speedup = lstm_training_time / gru_training_time
        print(f"  GRU is {speedup:.2f}x faster than LSTM")
    else:
        speedup = gru_training_time / lstm_training_time
        print(f"  LSTM is {speedup:.2f}x faster than GRU")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNext step: Run evaluation/compare_models.py to evaluate both models")


if __name__ == "__main__":
    main()
