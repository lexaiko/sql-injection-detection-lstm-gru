"""
Utility script untuk memindahkan SQL_Dataset.csv ke folder yang benar
"""

import shutil
import os


def setup_data():
    """
    Pindahkan dataset ke folder data/raw
    """
    source = "../SQL_Dataset.csv"
    destination = "../data/raw/SQL_Dataset.csv"
    
    if os.path.exists(source):
        # Pastikan folder destination ada
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        
        # Copy file
        shutil.copy(source, destination)
        print(f"✓ Dataset copied to {destination}")
        print(f"\nYou can now run: python src/preprocessing/data_preprocessing.py")
    else:
        print(f"✗ Dataset not found at {source}")
        print(f"\nPlease ensure SQL_Dataset.csv is in the project root directory")


if __name__ == "__main__":
    setup_data()
