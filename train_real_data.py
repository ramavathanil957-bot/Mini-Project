#!/usr/bin/env python3
"""
Simplified script to train with real HAM10000 data
"""

import os
import sys
import kagglehub

def main():
    print("🏥 TRAINING WITH REAL HAM10000 DATA")
    print("=" * 50)
    
    # Check if kagglehub is available
    try:
        import kagglehub
        print("✅ kagglehub is available")
    except ImportError:
        print("❌ kagglehub not found. Installing...")
        os.system(f"{sys.executable} -m pip install kagglehub")
        import kagglehub
    
    print("📥 Downloading HAM10000 dataset...")
    try:
        # Download dataset
        path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
        print(f"✅ Dataset downloaded to: {path}")
        
        # Run the training script
        print("\n🚀 Starting training with real data...")
        os.system(f"{sys.executable} download_and_train.py")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\n💡 Alternative options:")
        print("1. Use lightweight synthetic data: python train_lightweight.py")
        print("2. Download dataset manually from Kaggle")
        print("3. Check internet connection and Kaggle access")

if __name__ == "__main__":
    main()
