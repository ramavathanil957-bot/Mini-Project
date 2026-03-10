#!/usr/bin/env python3
"""
Download subset of HAM10000 dataset and train with real data
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import kagglehub

def download_ham10000_subset():
    """Download a subset of HAM10000 dataset"""
    print("📥 Downloading HAM10000 dataset from Kaggle...")
    
    try:
        # Download dataset
        path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
        print(f"✅ Dataset downloaded to: {path}")
        
        # Create subset directory
        subset_dir = "data/ham10000_subset"
        os.makedirs(subset_dir, exist_ok=True)
        
        # Load metadata
        metadata_path = os.path.join(path, "HAM10000_metadata.csv")
        metadata_df = pd.read_csv(metadata_path)
        
        print(f"📊 Full dataset: {len(metadata_df)} images")
        
        # Create balanced subset (50 images per class = 350 total)
        subset_metadata = []
        images_per_class = 50
        
        lesion_types = metadata_df['dx'].unique()
        
        for lesion_type in lesion_types:
            class_samples = metadata_df[metadata_df['dx'] == lesion_type].head(images_per_class)
            subset_metadata.append(class_samples)
        
        subset_metadata_df = pd.concat(subset_metadata, ignore_index=True)
        
        print(f"📊 Subset: {len(subset_metadata_df)} images ({images_per_class} per class)")
        
        # Copy images to subset directory
        print("📁 Copying images to subset directory...")
        
        # Find image files in both part directories
        image_dirs = []
        for part_dir in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
            part_path = os.path.join(path, part_dir)
            if os.path.exists(part_path):
                image_dirs.append(part_path)
        
        copied_count = 0
        for _, row in tqdm(subset_metadata_df.iterrows(), total=len(subset_metadata_df)):
            image_id = row['image_id']
            image_filename = f"{image_id}.jpg"
            
            # Look for image in both directories
            source_path = None
            for img_dir in image_dirs:
                potential_path = os.path.join(img_dir, image_filename)
                if os.path.exists(potential_path):
                    source_path = potential_path
                    break
            
            if source_path:
                dest_path = os.path.join(subset_dir, image_filename)
                shutil.copy2(source_path, dest_path)
                copied_count += 1
            else:
                print(f"⚠️  Image not found: {image_filename}")
        
        print(f"✅ Copied {copied_count} images to {subset_dir}")
        
        # Save subset metadata
        subset_metadata_path = os.path.join(subset_dir, "metadata.csv")
        subset_metadata_df.to_csv(subset_metadata_path, index=False)
        
        return subset_dir, subset_metadata_path
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {str(e)}")
        print("💡 Make sure kagglehub is installed: pip install kagglehub")
        return None, None

def create_training_config():
    """Configuration for subset training"""
    return {
        'image_size': (128, 128),  # Smaller for faster training
        'cnn_models': ['efficientnet'],  # Single model for speed
        'test_size': 0.2,
        'val_size': 0.2,
        'random_state': 42,
        'pso_particles': 8,  # Small but effective
        'pso_iterations': 20,  # Moderate iterations
        'ml_classifier': 'random_forest',
        'use_ensemble': False,  # Single classifier for speed
        'use_adaptive_pso': True  # Use adaptive PSO for better convergence
    }

def train_with_real_data(data_dir, metadata_path):
    """Train pipeline with real HAM10000 subset"""
    print("=" * 60)
    print("🏥 TRAINING WITH REAL HAM10000 SUBSET")
    print("=" * 60)
    
    # Add src to path
    sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
    
    from src.main_pipeline import SkinCancerDetectionPipeline
    from src.data_preprocessing import load_ham10000_metadata, prepare_image_paths_and_labels
    
    # Get configuration
    config = create_training_config()
    
    print("\n⚙️  Training Configuration:")
    print("-" * 40)
    for key, value in config.items():
        print(f"{key:20}: {value}")
    print("-" * 40)
    
    try:
        # Load metadata
        metadata_df = load_ham10000_metadata(metadata_path)
        print(f"\n📊 Dataset loaded: {len(metadata_df)} samples")
        print("Class distribution:")
        print(metadata_df['cell_type'].value_counts())
        
        # Prepare image paths and labels
        image_paths, labels = prepare_image_paths_and_labels(data_dir, metadata_df)
        print(f"✅ Found {len(image_paths)} valid images")
        
        # Initialize pipeline
        pipeline = SkinCancerDetectionPipeline(config)
        
        # Load and preprocess data
        print("\n🔄 Preprocessing images...")
        images, labels_categorical, class_names = pipeline.preprocessor.preprocess_dataset(image_paths, labels)
        
        print(f"📏 Image shape: {images.shape}")
        print(f"🏷️  Classes: {class_names}")
        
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
        
        print(f"📊 Data split:")
        print(f"  Training: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Test: {len(X_test)} samples")
        
        # Extract features
        print("\n🧠 Extracting CNN features...")
        features = pipeline.feature_extractor.extract_features(X_train)
        print(f"📏 Feature shape: {features.shape}")
        
        # PSO feature selection
        print("\n🎯 Running PSO feature selection...")
        y_train_indices = np.argmax(y_train, axis=1)
        selected_features, best_score = pipeline.pso_optimizer.optimize(features, y_train_indices, cv=3)
        
        X_train_selected = pipeline.pso_optimizer.transform_data(features)
        print(f"✅ Selected {np.sum(selected_features)}/{features.shape[1]} features")
        print(f"🏆 Best CV score: {best_score:.4f}")
        
        # Extract and select features for validation/test
        print("\n🔍 Processing validation and test sets...")
        X_val_features = pipeline.feature_extractor.extract_features(X_val)
        X_val_selected = pipeline.pso_optimizer.transform_data(X_val_features)
        
        X_test_features = pipeline.feature_extractor.extract_features(X_test)
        X_test_selected = pipeline.pso_optimizer.transform_data(X_test_features)
        
        # Train classifier
        print("\n🎓 Training classifier...")
        pipeline.train_classifier(X_train_selected, y_train, X_val_selected, y_val)
        
        # Evaluate on test set
        print("\n📈 Evaluating on test set...")
        accuracy, report = pipeline.evaluate_test_set(X_test_selected, y_test)
        
        # Save model
        save_dir = "models/real_data_pipeline"
        pipeline.save_pipeline(save_dir)
        
        print(f"\n🎉 Training completed successfully!")
        print(f"📊 Test Accuracy: {accuracy:.4f}")
        print(f"💾 Model saved to: {save_dir}")
        
        return pipeline, accuracy
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

def test_real_model(pipeline):
    """Test the trained model with sample images"""
    print("\n" + "=" * 50)
    print("🧪 TESTING TRAINED MODEL")
    print("=" * 50)
    
    # Find a test image
    test_dir = "data/ham10000_subset"
    if os.path.exists(test_dir):
        image_files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
        if image_files:
            test_image = os.path.join(test_dir, image_files[0])
            
            try:
                result = pipeline.predict_single_image(test_image)
                print("🔍 Test Prediction Results:")
                print(f"  Predicted Class: {result['predicted_class']}")
                print(f"  Confidence: {result['confidence']:.4f}")
                print("  All Probabilities:")
                for cls, prob in result['probabilities'].items():
                    print(f"    {cls}: {prob:.4f}")
                    
            except Exception as e:
                print(f"❌ Test failed: {str(e)}")
        else:
            print("❌ No test images found")
    else:
        print("❌ Test directory not found")

def main():
    """Main function"""
    print("🚀 HAM10000 REAL DATA TRAINING")
    print("=" * 60)
    
    # Step 1: Download dataset
    data_dir, metadata_path = download_ham10000_subset()
    
    if not data_dir or not metadata_path:
        print("❌ Failed to download dataset")
        return
    
    # Step 2: Train model
    pipeline, accuracy = train_with_real_data(data_dir, metadata_path)
    
    if pipeline:
        # Step 3: Test model
        test_real_model(pipeline)
        
        print("\n" + "=" * 60)
        print("🎉 REAL DATA TRAINING COMPLETED!")
        print("=" * 60)
        print(f"📊 Final Accuracy: {accuracy:.4f}")
        print("\n🚀 Next steps:")
        print("1. Launch web app: python app.py")
        print("2. Upload real skin lesion images")
        print("3. View predictions and explanations")
        print("\n💡 This model uses real medical data!")
        print("⚠️  Still for research/educational use only")
    else:
        print("\n❌ Training failed. Check error messages above.")

if __name__ == "__main__":
    main()
