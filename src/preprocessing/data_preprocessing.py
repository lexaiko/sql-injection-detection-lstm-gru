"""
FASE 1: Data Preprocessing untuk SQL Injection Detection
- Data Cleaning
- Character-level Tokenization
- Vectorization & Padding
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle
import os


class SQLInjectionPreprocessor:
    """
    Class untuk preprocessing dataset SQL Injection dengan character-level analysis
    """
    
    def __init__(self, max_length=200):
        """
        Args:
            max_length: Panjang maksimum sequence (untuk padding)
        """
        self.max_length = max_length
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        
    def load_data(self, filepath):
        """
        Load dataset dari CSV
        
        Args:
            filepath: Path ke file SQL_Dataset.csv
        
        Returns:
            df: DataFrame dengan kolom Query dan Label
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"Dataset loaded: {len(df)} records")
        print(f"Columns: {df.columns.tolist()}")
        
        # Cek distribusi label
        print(f"\nLabel Distribution:")
        print(df['Label'].value_counts())
        
        return df
    
    def clean_data(self, df):
        """
        Pembersihan data dasar
        
        Args:
            df: DataFrame input
        
        Returns:
            df: DataFrame yang sudah dibersihkan
        """
        print("\nCleaning data...")
        
        # Hapus baris dengan missing values
        df = df.dropna()
        
        # Konversi query ke string (jika ada tipe data mixed)
        df['Query'] = df['Query'].astype(str)
        
        # Normalisasi: lowercase
        df['Query'] = df['Query'].str.lower()
        
        # Hapus whitespace berlebih
        df['Query'] = df['Query'].str.strip()
        df['Query'] = df['Query'].str.replace(r'\s+', ' ', regex=True)
        
        print(f"Data cleaned: {len(df)} records remaining")
        
        return df
    
    def build_vocabulary(self, queries):
        """
        Bangun vocabulary dari karakter unik dalam dataset
        
        Args:
            queries: List of query strings
        """
        print("\nBuilding character vocabulary...")
        
        # Kumpulkan semua karakter unik
        all_chars = set()
        for query in queries:
            all_chars.update(query)
        
        # Tambahkan special tokens
        all_chars = ['<PAD>', '<UNK>'] + sorted(list(all_chars))
        
        # Buat mapping char <-> index
        self.char_to_idx = {char: idx for idx, char in enumerate(all_chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.vocab_size = len(all_chars)
        
        print(f"Vocabulary size: {self.vocab_size} unique characters")
        print(f"Sample characters: {list(all_chars)[:20]}")
    
    def tokenize_character_level(self, query):
        """
        Tokenisasi query menjadi sequence of character indices
        
        Args:
            query: String query SQL
        
        Returns:
            tokens: List of character indices
        """
        tokens = []
        for char in query:
            if char in self.char_to_idx:
                tokens.append(self.char_to_idx[char])
            else:
                tokens.append(self.char_to_idx['<UNK>'])  # Unknown character
        
        return tokens
    
    def pad_sequences(self, sequences):
        """
        Padding sequences ke panjang yang sama
        
        Args:
            sequences: List of token sequences
        
        Returns:
            padded: Numpy array dengan shape (n_samples, max_length)
        """
        padded = np.zeros((len(sequences), self.max_length), dtype=np.int32)
        
        for i, seq in enumerate(sequences):
            if len(seq) > self.max_length:
                # Truncate jika terlalu panjang
                padded[i] = seq[:self.max_length]
            else:
                # Pad dengan token <PAD>
                padded[i, :len(seq)] = seq
        
        return padded
    
    def preprocess_pipeline(self, df):
        """
        Pipeline lengkap preprocessing
        
        Args:
            df: DataFrame input
        
        Returns:
            X: Padded sequences (numpy array)
            y: Labels (numpy array)
        """
        # Clean data
        df = self.clean_data(df)
        
        # Build vocabulary
        self.build_vocabulary(df['Query'].tolist())
        
        # Tokenize semua queries
        print("\nTokenizing queries...")
        tokenized = [self.tokenize_character_level(query) for query in df['Query']]
        
        # Padding
        print("Padding sequences...")
        X = self.pad_sequences(tokenized)
        
        # Extract labels
        y = df['Label'].values
        
        print(f"\nPreprocessing complete!")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """
        Split data menjadi train, validation, dan test sets
        
        Args:
            X: Feature array
            y: Label array
            test_size: Proporsi data test
            val_size: Proporsi data validation (dari training set)
            random_state: Random seed
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        print("\nSplitting data...")
        
        # Split train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train vs validation
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        print(f"Training set: {X_train.shape[0]} samples ({y_train.mean()*100:.1f}% positive)")
        print(f"Validation set: {X_val.shape[0]} samples ({y_val.mean()*100:.1f}% positive)")
        print(f"Test set: {X_test.shape[0]} samples ({y_test.mean()*100:.1f}% positive)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessor(self, filepath):
        """
        Save preprocessor (vocabulary, etc.) ke file
        """
        data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char,
            'vocab_size': self.vocab_size,
            'max_length': self.max_length
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"\nPreprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """
        Load preprocessor dari file
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.char_to_idx = data['char_to_idx']
        self.idx_to_char = data['idx_to_char']
        self.vocab_size = data['vocab_size']
        self.max_length = data['max_length']
        
        print(f"Preprocessor loaded from {filepath}")


def main():
    """
    Main function untuk menjalankan preprocessing pipeline
    """
    # Path setup - menggunakan absolute path
    import sys
    from pathlib import Path
    
    # Get project root directory
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    
    RAW_DATA_PATH = project_root / "data" / "raw" / "SQL_Dataset.csv"
    PROCESSED_DATA_DIR = project_root / "data" / "processed"
    
    # Convert to string
    RAW_DATA_PATH = str(RAW_DATA_PATH)
    PROCESSED_DATA_DIR = str(PROCESSED_DATA_DIR)
    
    # Pastikan folder processed ada
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Initialize preprocessor
    preprocessor = SQLInjectionPreprocessor(max_length=200)
    
    # Load dan preprocess data
    df = preprocessor.load_data(RAW_DATA_PATH)
    X, y = preprocessor.preprocess_pipeline(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    # Save processed data
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_val.npy'), X_val)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'y_val.npy'), y_val)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'y_test.npy'), y_test)
    
    # Save preprocessor
    preprocessor.save_preprocessor(
        os.path.join(PROCESSED_DATA_DIR, 'preprocessor.pkl')
    )
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"\nProcessed data saved to: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
