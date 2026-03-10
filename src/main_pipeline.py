import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import cv2
from tqdm import tqdm

# Import our modules
from data_preprocessing import DataPreprocessor, load_ham10000_metadata, prepare_image_paths_and_labels
from cnn_features import CNNFeatureExtractor, FineTunedCNN
from pso_feature_selection import ParticleSwarmOptimization, AdaptivePSO, evaluate_feature_selection
from ml_classifiers import MLClassifier, EnsembleClassifier, compare_classifiers
from xai_visualization import XAIWrapper

class SkinCancerDetectionPipeline:
    """Main pipeline for skin cancer detection using CNN, PSO, and ML"""
    
    def __init__(self, config=None):
        self.config = config or self._get_default_config()
        self.preprocessor = None
        self.feature_extractor = None
        self.pso_optimizer = None
        self.classifier = None
        self.ensemble = None
        self.xai_wrapper = None
        self.class_names = None
        self.is_trained = False
    
    def _get_default_config(self):
        """Get default configuration"""
        return {
            'image_size': (224, 224),
            'cnn_models': ['xception', 'efficientnet'],
            'test_size': 0.2,
            'val_size': 0.2,
            'random_state': 42,
            'pso_particles': 30,
            'pso_iterations': 100,
            'ml_classifier': 'random_forest',
            'use_ensemble': True,
            'use_adaptive_pso': True
        }
    
    def load_data(self, data_dir, metadata_path):
        """Load and preprocess data"""
        print("=" * 50)
        print("LOADING AND PREPROCESSING DATA")
        print("=" * 50)
        
        # Load metadata
        metadata_df = load_ham10000_metadata(metadata_path)
        print(f"Loaded metadata with {len(metadata_df)} samples")
        print(f"Class distribution:")
        print(metadata_df['cell_type'].value_counts())
        
        # Prepare image paths and labels
        image_paths, labels = prepare_image_paths_and_labels(data_dir, metadata_df)
        print(f"Found {len(image_paths)} valid images")
        
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(self.config['image_size'])
        
        # Preprocess dataset
        images, labels_categorical, class_names = self.preprocessor.preprocess_dataset(image_paths, labels)
        self.class_names = class_names
        
        print(f"Dataset shape: {images.shape}")
        print(f"Classes: {class_names}")
        
        return images, labels_categorical, class_names
    
    def extract_features(self, images):
        """Extract CNN features"""
        print("=" * 50)
        print("EXTRACTING CNN FEATURES")
        print("=" * 50)
        
        # Initialize feature extractor
        self.feature_extractor = CNNFeatureExtractor(
            models=self.config['cnn_models'],
            input_shape=(*self.config['image_size'], 3)
        )
        
        # Extract features
        if len(self.config['cnn_models']) > 1:
            fused_features, individual_features = self.feature_extractor.extract_features(images)
            print(f"Fused feature dimension: {fused_features.shape[1]}")
            
            for model_name, features in individual_features.items():
                print(f"{model_name} feature dimension: {features.shape[1]}")
            
            return fused_features, individual_features
        else:
            features = self.feature_extractor.extract_features(images, self.config['cnn_models'][0])
            print(f"Feature dimension: {features.shape[1]}")
            return features
    
    def select_features(self, X, y):
        """Select features using PSO"""
        print("=" * 50)
        print("FEATURE SELECTION USING PSO")
        print("=" * 50)
        
        # Convert to class indices for PSO
        y_indices = np.argmax(y, axis=1)
        
        # Initialize PSO optimizer
        if self.config['use_adaptive_pso']:
            self.pso_optimizer = AdaptivePSO(
                n_particles=self.config['pso_particles'],
                max_iter=self.config['pso_iterations']
            )
        else:
            self.pso_optimizer = ParticleSwarmOptimization(
                n_particles=self.config['pso_particles'],
                max_iter=self.config['pso_iterations']
            )
        
        # Run PSO optimization
        selected_features, best_score = self.pso_optimizer.optimize(X, y_indices)
        
        # Transform data
        X_selected = self.pso_optimizer.transform_data(X)
        
        print(f"Feature selection completed!")
        print(f"Selected {np.sum(selected_features)} out of {X.shape[1]} features")
        print(f"Best CV score: {best_score:.4f}")
        
        return X_selected, selected_features
    
    def train_classifier(self, X_train, y_train, X_val, y_val):
        """Train machine learning classifier"""
        print("=" * 50)
        print("TRAINING MACHINE LEARNING CLASSIFIER")
        print("=" * 50)
        
        # Convert categorical to indices
        y_train_indices = np.argmax(y_train, axis=1)
        y_val_indices = np.argmax(y_val, axis=1)
        
        if self.config['use_ensemble']:
            # Train ensemble
            self.ensemble = EnsembleClassifier()
            self.ensemble.train(X_train, y_train_indices)
            
            # Evaluate ensemble
            ensemble_accuracy, ensemble_report, _ = self.ensemble.evaluate(
                X_val, y_val_indices, self.class_names
            )
            
            # Get individual classifier scores
            individual_scores = self.ensemble.get_individual_scores(X_val, y_val_indices)
            
            print("\nIndividual Classifier Scores:")
            for clf_type, score in individual_scores.items():
                print(f"{clf_type}: {score:.4f}")
            
            print(f"\nEnsemble Accuracy: {ensemble_accuracy:.4f}")
            
        else:
            # Train single classifier
            self.classifier = MLClassifier(self.config['ml_classifier'])
            self.classifier.train(X_train, y_train_indices)
            
            # Evaluate classifier
            accuracy, report, _ = self.classifier.evaluate(
                X_val, y_val_indices, self.class_names
            )
            
            print(f"Classifier Accuracy: {accuracy:.4f}")
    
    def train_full_pipeline(self, data_dir, metadata_path):
        """Train the complete pipeline"""
        print("STARTING FULL PIPELINE TRAINING")
        print("=" * 60)
        
        # Load and preprocess data
        images, labels, class_names = self.load_data(data_dir, metadata_path)
        
        # Split data
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            images, labels, 
            test_size=self.config['test_size'], 
            random_state=self.config['random_state'],
            stratify=np.argmax(labels, axis=1)
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=self.config['val_size'],
            random_state=self.config['random_state'],
            stratify=np.argmax(y_train_full, axis=1)
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Extract features
        features = self.extract_features(X_train)
        
        # Select features
        X_train_selected, selected_features = self.select_features(features, y_train)
        
        # Extract and select features for validation and test sets
        X_val_features = self.extract_features(X_val)
        if isinstance(X_val_features, tuple):
            X_val_features = X_val_features[0]  # Take fused features
        
        X_test_features = self.extract_features(X_test)
        if isinstance(X_test_features, tuple):
            X_test_features = X_test_features[0]  # Take fused features
        
        X_val_selected = self.pso_optimizer.transform_data(X_val_features)
        X_test_selected = self.pso_optimizer.transform_data(X_test_features)
        
        # Train classifier
        self.train_classifier(X_train_selected, y_train, X_val_selected, y_val)
        
        # Evaluate on test set
        self.evaluate_test_set(X_test_selected, y_test)
        
        # Setup XAI wrapper
        self.setup_xai_wrapper()
        
        self.is_trained = True
        print("\nPIPELINE TRAINING COMPLETED!")
        print("=" * 60)
    
    def evaluate_test_set(self, X_test, y_test):
        """Evaluate on test set"""
        print("=" * 50)
        print("TEST SET EVALUATION")
        print("=" * 50)
        
        y_test_indices = np.argmax(y_test, axis=1)
        
        if self.config['use_ensemble']:
            accuracy, report, probabilities = self.ensemble.evaluate(
                X_test, y_test_indices, self.class_names
            )
        else:
            accuracy, report, probabilities = self.classifier.evaluate(
                X_test, y_test_indices, self.class_names
            )
        
        # Plot confusion matrix
        self._plot_confusion_matrix(y_test_indices, probabilities.argmax(axis=1))
        
        return accuracy, report
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    def setup_xai_wrapper(self):
        """Setup XAI wrapper"""
        if self.feature_extractor and hasattr(self.feature_extractor, 'feature_extractors'):
            # Get first CNN model for XAI
            first_model_name = self.config['cnn_models'][0]
            cnn_model = self.feature_extractor.feature_extractors[first_model_name]['model']
        else:
            print("Warning: No CNN model available for XAI")
            return
        
        # Get ML model
        ml_model = self.ensemble if self.config['use_ensemble'] else self.classifier
        
        # Setup XAI wrapper
        self.xai_wrapper = XAIWrapper(cnn_model, ml_model, self.class_names)
        
        # Setup SHAP with background data
        if hasattr(self, 'X_train_selected'):
            self.xai_wrapper.setup_shap(self.X_train_selected)
    
    def predict_single_image(self, image_path, explain=False):
        """Predict single image"""
        if not self.is_trained:
            raise ValueError("Pipeline not trained yet!")
        
        # Load and preprocess image
        img = self.preprocessor.load_image(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Extract features
        features = self.feature_extractor.extract_features(img[np.newaxis, ...])
        if isinstance(features, tuple):
            features = features[0]  # Take fused features
        
        # Select features
        features_selected = self.pso_optimizer.transform_data(features)
        
        # Make prediction
        if self.config['use_ensemble']:
            probabilities = self.ensemble.predict_proba(features_selected)
            prediction = self.ensemble.predict(features_selected)[0]
        else:
            probabilities = self.classifier.predict_proba(features_selected)
            prediction = self.classifier.predict(features_selected)[0]
        
        predicted_class = self.class_names[prediction]
        confidence = probabilities[0][prediction]
        
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': {self.class_names[i]: prob for i, prob in enumerate(probabilities[0])}
        }
        
        if explain and self.xai_wrapper:
            # Generate explanations
            explanation = self.xai_wrapper.explain_image(image_path)
            result.update(explanation)
        
        return result
    
    def save_pipeline(self, save_dir):
        """Save the trained pipeline"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Save preprocessor
        joblib.dump(self.preprocessor, os.path.join(save_dir, 'preprocessor.pkl'))
        
        # Save feature extractor
        self.feature_extractor.save_models(os.path.join(save_dir, 'cnn_models'))
        
        # Save PSO optimizer
        joblib.dump(self.pso_optimizer, os.path.join(save_dir, 'pso_optimizer.pkl'))
        
        # Save classifier(s)
        if self.config['use_ensemble']:
            joblib.dump(self.ensemble, os.path.join(save_dir, 'ensemble.pkl'))
        else:
            self.classifier.save_model(os.path.join(save_dir, 'ml_classifier.pkl'))
        
        # Save configuration and class names
        joblib.dump(self.config, os.path.join(save_dir, 'config.pkl'))
        joblib.dump(self.class_names, os.path.join(save_dir, 'class_names.pkl'))
        
        print(f"Pipeline saved to {save_dir}")
    
    def load_pipeline(self, load_dir):
        """Load a trained pipeline"""
        # Load preprocessor
        self.preprocessor = joblib.load(os.path.join(load_dir, 'preprocessor.pkl'))
        
        # Load feature extractor
        self.feature_extractor = CNNFeatureExtractor(self.config['cnn_models'])
        self.feature_extractor.load_models(os.path.join(load_dir, 'cnn_models'))
        
        # Load PSO optimizer
        self.pso_optimizer = joblib.load(os.path.join(load_dir, 'pso_optimizer.pkl'))
        
        # Load classifier(s)
        if self.config['use_ensemble']:
            self.ensemble = joblib.load(os.path.join(load_dir, 'ensemble.pkl'))
        else:
            self.classifier = MLClassifier(self.config['ml_classifier'])
            self.classifier.load_model(os.path.join(load_dir, 'ml_classifier.pkl'))
        
        # Load configuration and class names
        self.config = joblib.load(os.path.join(load_dir, 'config.pkl'))
        self.class_names = joblib.load(os.path.join(load_dir, 'class_names.pkl'))
        
        # Setup XAI wrapper
        self.setup_xai_wrapper()
        
        self.is_trained = True
        print(f"Pipeline loaded from {load_dir}")

def main():
    """Main function to run the pipeline"""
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
    
    # Initialize pipeline
    pipeline = SkinCancerDetectionPipeline(config)
    
    # Train pipeline (you need to provide actual data paths)
    # pipeline.train_full_pipeline(
    #     data_dir='path/to/ham10000_images',
    #     metadata_path='path/to/HAM10000_metadata.csv'
    # )
    
    print("Pipeline setup completed!")
    print("To train the pipeline, call:")
    print("pipeline.train_full_pipeline(data_dir, metadata_path)")
    
    return pipeline

if __name__ == "__main__":
    pipeline = main()
