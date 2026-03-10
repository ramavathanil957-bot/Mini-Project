#!/usr/bin/env python3
"""
Lightweight training script for quick testing with minimal data
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.main_pipeline import SkinCancerDetectionPipeline

def create_minimal_dataset():
    """Create a minimal synthetic dataset for quick testing"""
    print("Creating minimal synthetic dataset...")
    
    # Create directories
    os.makedirs("data/minimal_dataset", exist_ok=True)
    
    # Create metadata
    lesion_types = ['Melanocytic Nevus', 'Melanoma', 'Basal Cell Carcinoma', 
                   'Benign Keratosis', 'Actinic Keratosis', 'Dermatofibroma', 'Vascular Lesion']
    
    # Create balanced dataset with 10 samples per class
    metadata = []
    for i, lesion_type in enumerate(lesion_types):
        for j in range(10):
            metadata.append({
                'image_id': f'sample_{i:03d}_{j:03d}',
                'dx': lesion_type,
                'dx_type': 'histo',
                'age': np.random.randint(20, 80),
                'sex': np.random.choice(['male', 'female']),
                'localization': np.random.choice(['back', 'face', 'arm', 'leg', 'chest'])
            })
    
    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv("data/minimal_dataset/metadata.csv", index=False)
    
    # Create synthetic images
    print("Generating synthetic images...")
    for i, row in metadata_df.iterrows():
        # Create different patterns for different lesion types
        img_array = create_synthetic_lesion_image(row['dx'])
        
        # Save image
        img = Image.fromarray(img_array.astype(np.uint8))
        img.save(f"data/minimal_dataset/{row['image_id']}.jpg")
        
        if (i + 1) % 10 == 0:
            print(f"Created {i + 1}/{len(metadata_df)} images")
    
    print(f"Minimal dataset created with {len(metadata_df)} samples")
    return "data/minimal_dataset", "data/minimal_dataset/metadata.csv"

def create_synthetic_lesion_image(lesion_type):
    """Create a synthetic lesion image based on lesion type"""
    # Base image
    img = np.random.randint(180, 220, (224, 224, 3), dtype=np.uint8)
    
    # Add lesion pattern based on type
    if lesion_type == 'Melanocytic Nevus':
        # Brown circular lesion
        center = (np.random.randint(50, 174), np.random.randint(50, 174))
        radius = np.random.randint(20, 40)
        cv2.circle(img, center, radius, (120, 80, 60), -1)
        
    elif lesion_type == 'Melanoma':
        # Irregular dark lesion
        points = np.random.randint(30, 194, (8, 2))
        cv2.fillPoly(img, [points], (60, 40, 30))
        
    elif lesion_type == 'Basal Cell Carcinoma':
        # Pearly lesion with ulceration
        center = (np.random.randint(50, 174), np.random.randint(50, 174))
        radius = np.random.randint(15, 35)
        cv2.circle(img, center, radius, (200, 180, 160), -1)
        cv2.circle(img, center, radius//3, (100, 80, 60), -1)
        
    elif lesion_type == 'Benign Keratosis':
        # Scaly lesion
        for _ in range(20):
            x, y = np.random.randint(30, 194, 2)
            cv2.circle(img, (x, y), np.random.randint(5, 15), (180, 140, 100), -1)
        
    elif lesion_type == 'Actinic Keratosis':
        # Rough surface
        noise = np.random.normal(0, 10, (224, 224, 3))
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        cv2.rectangle(img, (50, 50), (174, 174), (160, 120, 80), -1)
        
    elif lesion_type == 'Dermatofibroma':
        # Firm papule
        center = (np.random.randint(50, 174), np.random.randint(50, 174))
        radius = np.random.randint(10, 25)
        cv2.circle(img, center, radius, (140, 100, 80), -1)
        
    elif lesion_type == 'Vascular Lesion':
        # Red/purple lesion
        center = (np.random.randint(50, 174), np.random.randint(50, 174))
        radius = np.random.randint(15, 30)
        cv2.circle(img, center, radius, (150, 60, 80), -1)
    
    # Add noise and texture
    noise = np.random.normal(0, 5, (224, 224, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img

def create_lightweight_config():
    """Lightweight configuration for fast training"""
    return {
        'image_size': (128, 128),  # Smaller images for faster processing
        'cnn_models': ['efficientnet'],  # Single model for speed
        'test_size': 0.3,
        'val_size': 0.3,
        'random_state': 42,
        'pso_particles': 5,  # Very small PSO population
        'pso_iterations': 10,  # Few iterations
        'ml_classifier': 'random_forest',
        'use_ensemble': False,  # Single classifier for speed
        'use_adaptive_pso': False  # Standard PSO for simplicity
    }

def train_lightweight_pipeline():
    """Train the lightweight pipeline"""
    print("=" * 60)
    print("LIGHTWEIGHT SKIN CANCER DETECTION TRAINING")
    print("=" * 60)
    
    # Create minimal dataset
    data_dir, metadata_path = create_minimal_dataset()
    
    # Get lightweight config
    config = create_lightweight_config()
    
    print("\nLIGHTWEIGHT CONFIGURATION:")
    print("-" * 40)
    for key, value in config.items():
        print(f"{key:20}: {value}")
    print("-" * 40)
    
    # Initialize pipeline
    pipeline = SkinCancerDetectionPipeline(config)
    
    try:
        # Load and preprocess data
        print("\nLoading and preprocessing data...")
        metadata_df = pd.read_csv(metadata_path)
        
        # Prepare image paths and labels
        image_paths = [os.path.join(data_dir, f"{row['image_id']}.jpg") for _, row in metadata_df.iterrows()]
        labels = row['dx'].tolist() if len(metadata_df) > 0 else []
        
        # Preprocess
        images, labels_categorical, class_names = pipeline.preprocessor.preprocess_dataset(image_paths, labels)
        
        print(f"Dataset loaded: {images.shape[0]} samples, {images.shape[1]}x{images.shape[2]} pixels")
        print(f"Classes: {class_names}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            images, labels_categorical, 
            test_size=config['test_size'], 
            random_state=config['random_state'],
            stratify=np.argmax(labels_categorical, axis=1)
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=config['val_size'],
            random_state=config['random_state'],
            stratify=np.argmax(y_train, axis=1)
        )
        
        print(f"Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Extract features (single CNN model)
        print("\nExtracting CNN features...")
        features = pipeline.feature_extractor.extract_features(X_train)
        print(f"Features extracted: {features.shape}")
        
        # PSO feature selection
        print("\nRunning PSO feature selection...")
        y_train_indices = np.argmax(y_train, axis=1)
        selected_features, best_score = pipeline.pso_optimizer.optimize(features, y_train_indices, cv=3)
        
        X_train_selected = pipeline.pso_optimizer.transform_data(features)
        print(f"Features selected: {np.sum(selected_features)}/{features.shape[1]}")
        
        # Extract and select features for validation/test
        X_val_features = pipeline.feature_extractor.extract_features(X_val)
        X_val_selected = pipeline.pso_optimizer.transform_data(X_val_features)
        
        X_test_features = pipeline.feature_extractor.extract_features(X_test)
        X_test_selected = pipeline.pso_optimizer.transform_data(X_test_features)
        
        # Train classifier
        print("\nTraining classifier...")
        pipeline.train_classifier(X_train_selected, y_train, X_val_selected, y_val)
        
        # Evaluate
        print("\nEvaluating on test set...")
        accuracy, report = pipeline.evaluate_test_set(X_test_selected, y_test)
        
        # Save lightweight model
        save_dir = "models/lightweight_pipeline"
        pipeline.save_pipeline(save_dir)
        
        print(f"\n✅ Lightweight training completed!")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Model saved to: {save_dir}")
        print(f"Run web app: python app.py")
        
        return pipeline
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_lightweight_pipeline(pipeline):
    """Test the trained lightweight pipeline"""
    print("\n" + "=" * 50)
    print("TESTING LIGHTWEIGHT PIPELINE")
    print("=" * 50)
    
    # Test with a sample image
    test_image_path = "data/minimal_dataset/sample_000_000.jpg"
    
    if os.path.exists(test_image_path):
        try:
            result = pipeline.predict_single_image(test_image_path)
            print("Test Prediction Results:")
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print("All Probabilities:")
            for cls, prob in result['probabilities'].items():
                print(f"  {cls}: {prob:.4f}")
                
        except Exception as e:
            print(f"Test failed: {str(e)}")
    else:
        print("Test image not found")

def main():
    """Main function"""
    print("Starting lightweight training...")
    
    # Train pipeline
    pipeline = train_lightweight_pipeline()
    
    if pipeline:
        # Test pipeline
        test_lightweight_pipeline(pipeline)
        
        print("\n" + "=" * 60)
        print("LIGHTWEIGHT TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Run web interface: python app.py")
        print("2. Upload images to test predictions")
        print("3. For full dataset training: python train_model.py")
    else:
        print("\nTraining failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
