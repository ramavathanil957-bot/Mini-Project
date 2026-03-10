import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception, EfficientNetB0, ResNet50
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
import cv2

class CNNFeatureExtractor:
    def __init__(self, models=['efficientnet'], input_shape=(128, 128, 3)):  # Lightweight defaults
        self.models = models
        self.input_shape = input_shape
        self.feature_extractors = {}
        self._build_models()
    
    def _build_models(self):
        """Build CNN models for feature extraction"""
        for model_name in self.models:
            if model_name == 'xception':
                base_model = Xception(weights='imagenet', include_top=False, 
                                    input_shape=self.input_shape)
                # Add custom layers
                x = base_model.output
                x = GlobalAveragePooling2D()(x)
                x = Dense(1024, activation='relu')(x)
                x = Dropout(0.5)(x)
                
                model = Model(inputs=base_model.input, outputs=x)
                self.feature_extractors['xception'] = {
                    'model': model,
                    'preprocess': xception_preprocess
                }
                
            elif model_name == 'efficientnet':
                base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                           input_shape=self.input_shape)
                # Add custom layers
                x = base_model.output
                x = GlobalAveragePooling2D()(x)
                x = Dense(1024, activation='relu')(x)
                x = Dropout(0.5)(x)
                
                model = Model(inputs=base_model.input, outputs=x)
                self.feature_extractors['efficientnet'] = {
                    'model': model,
                    'preprocess': efficientnet_preprocess
                }
                
            elif model_name == 'resnet':
                base_model = ResNet50(weights='imagenet', include_top=False,
                                     input_shape=self.input_shape)
                # Add custom layers
                x = base_model.output
                x = GlobalAveragePooling2D()(x)
                x = Dense(1024, activation='relu')(x)
                x = Dropout(0.5)(x)
                
                model = Model(inputs=base_model.input, outputs=x)
                self.feature_extractors['resnet'] = {
                    'model': model,
                    'preprocess': resnet_preprocess
                }
    
    def extract_features(self, images, model_name=None):
        """Extract features from images using specified or all models"""
        if model_name and model_name in self.models:
            return self._extract_single_model(images, model_name)
        else:
            return self._extract_all_models(images)
    
    def _extract_single_model(self, images, model_name):
        """Extract features using a single model"""
        if model_name not in self.feature_extractors:
            raise ValueError(f"Model {model_name} not available")
        
        model_info = self.feature_extractors[model_name]
        model = model_info['model']
        preprocess_fn = model_info['preprocess']
        
        # Preprocess images
        if preprocess_fn == xception_preprocess:
            processed_images = np.array([preprocess_fn(img * 255) for img in images])
        else:
            processed_images = np.array([preprocess_fn(img) for img in images])
        
        # Extract features
        features = model.predict(processed_images, verbose=0)
        
        return features
    
    def _extract_all_models(self, images):
        """Extract features using all models and fuse them"""
        all_features = {}
        
        for model_name in self.models:
            print(f"Extracting features using {model_name}...")
            features = self._extract_single_model(images, model_name)
            all_features[model_name] = features
        
        # Feature fusion - concatenate all features
        fused_features = np.concatenate([all_features[model] for model in self.models], axis=1)
        
        return fused_features, all_features
    
    def get_feature_dimension(self):
        """Get the dimension of fused features"""
        total_dim = 0
        for model_name in self.models:
            # Each model outputs 1024 features
            total_dim += 1024
        return total_dim
    
    def save_models(self, save_dir):
        """Save the feature extraction models"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for model_name, model_info in self.feature_extractors.items():
            model_path = os.path.join(save_dir, f"{model_name}_feature_extractor.h5")
            model_info['model'].save(model_path)
            print(f"Saved {model_name} model to {model_path}")
    
    def load_models(self, load_dir):
        """Load the feature extraction models"""
        import os
        
        for model_name in self.models:
            model_path = os.path.join(load_dir, f"{model_name}_feature_extractor.h5")
            if os.path.exists(model_path):
                self.feature_extractors[model_name]['model'] = tf.keras.models.load_model(model_path)
                print(f"Loaded {model_name} model from {model_path}")

class FineTunedCNN:
    """Fine-tuned CNN for skin lesion classification"""
    
    def __init__(self, base_model='xception', num_classes=7, input_shape=(224, 224, 3)):
        self.base_model = base_model
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self._build_model()
    
    def _build_model(self):
        """Build fine-tuned model"""
        if self.base_model == 'xception':
            base_model = Xception(weights='imagenet', include_top=False, 
                                input_shape=self.input_shape)
        elif self.base_model == 'efficientnet':
            base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                       input_shape=self.input_shape)
        elif self.base_model == 'resnet':
            base_model = ResNet50(weights='imagenet', include_top=False,
                                 input_shape=self.input_shape)
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classification head
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile model
        self.model.compile(optimizer='adam', 
                          loss='categorical_crossentropy',
                          metrics=['accuracy'])
    
    def train(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        """Train the fine-tuned model"""
        # Preprocess data based on model
        if self.base_model == 'xception':
            X_train_proc = np.array([xception_preprocess(img * 255) for img in X_train])
            X_val_proc = np.array([xception_preprocess(img * 255) for img in X_val])
        elif self.base_model == 'efficientnet':
            X_train_proc = np.array([efficientnet_preprocess(img) for img in X_train])
            X_val_proc = np.array([efficientnet_preprocess(img) for img in X_val])
        elif self.base_model == 'resnet':
            X_train_proc = np.array([resnet_preprocess(img) for img in X_train])
            X_val_proc = np.array([resnet_preprocess(img) for img in X_val])
        
        # Train model
        history = self.model.fit(X_train_proc, y_train,
                                validation_data=(X_val_proc, y_val),
                                epochs=epochs, batch_size=batch_size,
                                verbose=1)
        
        return history
    
    def fine_tune(self, X_train, y_train, X_val, y_val, epochs=10, batch_size=32):
        """Fine-tune the model by unfreezing some layers"""
        # Unfreeze the top layers of the model
        for layer in self.model.layers[-20:]:
            layer.trainable = True
        
        # Re-compile with a lower learning rate
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                          loss='categorical_crossentropy',
                          metrics=['accuracy'])
        
        # Continue training
        history = self.model.fit(X_train, y_train,
                                validation_data=(X_val, y_val),
                                epochs=epochs, batch_size=batch_size,
                                verbose=1)
        
        return history
    
    def extract_intermediate_features(self, images, layer_name='global_average_pooling2d'):
        """Extract features from intermediate layer"""
        feature_model = Model(inputs=self.model.input,
                           outputs=self.model.get_layer(layer_name).output)
        
        return feature_model.predict(images, verbose=0)
