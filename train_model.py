#!/usr/bin/env python3
"""
Training script for the Skin Cancer Detection Pipeline
"""

import os
import sys
import argparse
import numpy as np
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.main_pipeline import SkinCancerDetectionPipeline
from src.data_preprocessing import load_ham10000_metadata, prepare_image_paths_and_labels

def download_ham10000_dataset():
    """Instructions for downloading HAM10000 dataset"""
    print("=" * 60)
    print("HAM10000 DATASET DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("""
To download the HAM10000 dataset:

1. Visit: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
2. Download the dataset
3. Extract the files to a folder structure like:
   
   data/
   ├── HAM10000_images_part_1/
   │   ├── ISIC_0024306.jpg
   │   ├── ISIC_0024307.jpg
   │   └── ...
   ├── HAM10000_images_part_2/
   │   ├── ISIC_0034298.jpg
   │   ├── ISIC_0034299.jpg
   │   └── ...
   └── HAM10000_metadata.csv

4. Update the paths in the training command below
    """)
    print("=" * 60)

def create_sample_data():
    """Create sample data for testing the pipeline"""
    print("Creating sample data for testing...")
    
    # Create sample directory structure
    os.makedirs("data/sample_images", exist_ok=True)
    
    # Create a sample metadata file
    import pandas as pd
    
    sample_metadata = pd.DataFrame({
        'image_id': ['sample_001', 'sample_002', 'sample_003', 'sample_004'],
        'dx': ['nv', 'mel', 'bkl', 'bcc'],
        'dx_type': ['histo', 'histo', 'histo', 'histo'],
        'age': [45, 60, 35, 50],
        'sex': ['male', 'female', 'male', 'female'],
        'localization': ['back', 'face', 'arm', 'leg']
    })
    
    sample_metadata.to_csv("data/sample_metadata.csv", index=False)
    
    # Create sample images (random noise)
    from PIL import Image
    import numpy as np
    
    for i in range(4):
        # Create random image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(f"data/sample_images/sample_{i+1:03d}.jpg")
    
    print("Sample data created successfully!")
    print("You can now test the pipeline with:")
    print("python train_model.py --data_dir data/sample_images --metadata_path data/sample_metadata.csv --sample")

def train_pipeline(data_dir, metadata_path, config_args=None):
    """Train the skin cancer detection pipeline"""
    
    # Configuration
    config = {
        'image_size': (224, 224),
        'cnn_models': ['xception', 'efficientnet'],
        'test_size': 0.2,
        'val_size': 0.2,
        'random_state': 42,
        'pso_particles': 20,  # Reduced for faster execution
        'pso_iterations': 50,  # Reduced for faster execution
        'ml_classifier': 'random_forest',
        'use_ensemble': True,
        'use_adaptive_pso': True
    }
    
    # Update config with provided arguments
    if config_args:
        config.update(config_args)
    
    print("PIPELINE CONFIGURATION:")
    print("=" * 40)
    for key, value in config.items():
        print(f"{key:20}: {value}")
    print("=" * 40)
    
    # Initialize pipeline
    pipeline = SkinCancerDetectionPipeline(config)
    
    try:
        # Train the pipeline
        pipeline.train_full_pipeline(data_dir, metadata_path)
        
        # Save the trained pipeline
        save_dir = "models/trained_pipeline"
        pipeline.save_pipeline(save_dir)
        
        print(f"\n✅ Training completed successfully!")
        print(f"Model saved to: {save_dir}")
        print(f"You can now run the app with: python app.py")
        
        return pipeline
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        print("Please check your data paths and try again.")
        return None

def evaluate_pipeline(pipeline, data_dir, metadata_path):
    """Evaluate the trained pipeline"""
    print("\n" + "=" * 50)
    print("EVALUATING TRAINED PIPELINE")
    print("=" * 50)
    
    # Load and preprocess data
    metadata_df = load_ham10000_metadata(metadata_path)
    image_paths, labels = prepare_image_paths_and_labels(data_dir, metadata_df)
    
    # Preprocess
    images, labels_categorical, class_names = pipeline.preprocessor.preprocess_dataset(image_paths, labels)
    
    # Split data
    _, X_test, _, y_test = train_test_split(
        images, labels_categorical, 
        test_size=0.2, 
        random_state=42,
        stratify=np.argmax(labels_categorical, axis=1)
    )
    
    # Extract features
    X_test_features = pipeline.extract_features(X_test)
    if isinstance(X_test_features, tuple):
        X_test_features = X_test_features[0]
    
    # Select features
    X_test_selected = pipeline.pso_optimizer.transform_data(X_test_features)
    
    # Evaluate
    accuracy, report = pipeline.evaluate_test_set(X_test_selected, y_test)
    
    print(f"\nFinal Test Accuracy: {accuracy:.4f}")
    
    return accuracy, report

def main():
    parser = argparse.ArgumentParser(description="Train Skin Cancer Detection Pipeline")
    
    parser.add_argument("--data_dir", type=str, 
                       help="Path to directory containing skin lesion images")
    parser.add_argument("--metadata_path", type=str,
                       help="Path to metadata CSV file")
    parser.add_argument("--sample", action="store_true",
                       help="Create and use sample data for testing")
    parser.add_argument("--download_instructions", action="store_true",
                       help="Show instructions for downloading HAM10000 dataset")
    parser.add_argument("--pso_particles", type=int, default=20,
                       help="Number of PSO particles (default: 20)")
    parser.add_argument("--pso_iterations", type=int, default=50,
                       help="Number of PSO iterations (default: 50)")
    parser.add_argument("--cnn_models", nargs='+', default=['xception', 'efficientnet'],
                       help="CNN models to use (default: xception efficientnet)")
    parser.add_argument("--use_ensemble", action="store_true", default=True,
                       help="Use ensemble classifier (default: True)")
    parser.add_argument("--use_adaptive_pso", action="store_true", default=True,
                       help="Use adaptive PSO (default: True)")
    
    args = parser.parse_args()
    
    # Show download instructions
    if args.download_instructions:
        download_ham10000_dataset()
        return
    
    # Create sample data
    if args.sample:
        create_sample_data()
        args.data_dir = "data/sample_images"
        args.metadata_path = "data/sample_metadata.csv"
    
    # Check if data paths are provided
    if not args.data_dir or not args.metadata_path:
        print("❌ Error: Please provide data_dir and metadata_path")
        print("Or use --sample to create sample data")
        print("Or use --download_instructions for dataset download help")
        return
    
    # Check if paths exist
    if not os.path.exists(args.data_dir):
        print(f"❌ Error: Data directory not found: {args.data_dir}")
        return
    
    if not os.path.exists(args.metadata_path):
        print(f"❌ Error: Metadata file not found: {args.metadata_path}")
        return
    
    # Prepare configuration
    config_args = {
        'pso_particles': args.pso_particles,
        'pso_iterations': args.pso_iterations,
        'cnn_models': args.cnn_models,
        'use_ensemble': args.use_ensemble,
        'use_adaptive_pso': args.use_adaptive_pso
    }
    
    # Train pipeline
    pipeline = train_pipeline(args.data_dir, args.metadata_path, config_args)
    
    if pipeline:
        # Evaluate pipeline
        try:
            evaluate_pipeline(pipeline, args.data_dir, args.metadata_path)
        except Exception as e:
            print(f"Evaluation failed: {str(e)}")

if __name__ == "__main__":
    main()
