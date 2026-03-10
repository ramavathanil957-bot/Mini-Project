import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
import shap
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries
import warnings
warnings.filterwarnings('ignore')

class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNN interpretability"""
    
    def __init__(self, model, class_indices):
        self.model = model
        self.class_indices = class_indices
        self.grad_model = None
        self._build_grad_model()
    
    def _build_grad_model(self):
        """Build model for gradient computation"""
        # Find the last convolutional layer
        last_conv_layer = None
        for layer in reversed(self.model.layers):
            if 'conv' in layer.name.lower():
                last_conv_layer = layer.name
                break
        
        if last_conv_layer is None:
            # If no conv layer found, use the last layer before GAP
            for layer in reversed(self.model.layers[:-1]):
                if hasattr(layer, 'output'):
                    last_conv_layer = layer.name
                    break
        
        self.grad_model = Model(
            inputs=[self.model.inputs],
            outputs=[self.model.get_layer(last_conv_layer).output, self.model.output]
        )
    
    def generate_heatmap(self, img_array, class_idx, eps=1e-8):
        """Generate Grad-CAM heatmap"""
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array)
            loss = predictions[:, class_idx]
        
        # Extract gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the feature maps
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()
    
    def visualize(self, img_array, true_class, pred_class, pred_prob, save_path=None):
        """Visualize Grad-CAM results"""
        # Generate heatmap
        heatmap = self.generate_heatmap(img_array, pred_class)
        
        # Resize heatmap to match image size
        img = img_array[0]
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Superimpose heatmap on original image
        superimposed_img = cv2.addWeighted(
            cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
            0.6, heatmap, 0.4, 0
        )
        
        # Convert back to RGB for display
        superimposed_img = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)
        
        # Plot results
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img)
        axes[0].set_title(f'Original Image\nTrue: {true_class}')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(heatmap)
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        # Superimposed
        axes[2].imshow(superimposed_img)
        axes[2].set_title(f'Superimposed\nPred: {pred_class} ({pred_prob:.2f})')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return superimposed_img

class SHAPExplainer:
    """SHAP (SHapley Additive exPlanations) for model interpretability"""
    
    def __init__(self, model, background_data=None):
        self.model = model
        self.background_data = background_data
        self.explainer = None
        self.shap_values = None
    
    def fit(self, X_background, n_background=100):
        """Fit SHAP explainer with background data"""
        # Sample background data
        if len(X_background) > n_background:
            indices = np.random.choice(len(X_background), n_background, replace=False)
            background = X_background[indices]
        else:
            background = X_background
        
        # Create explainer based on model type
        if hasattr(self.model, 'predict_proba'):
            # For sklearn models
            self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
        else:
            # For deep learning models
            self.explainer = shap.DeepExplainer(self.model, background)
        
        self.background_data = background
        print("SHAP explainer fitted!")
    
    def explain_instance(self, X_instance, class_names=None):
        """Explain a single instance"""
        if self.explainer is None:
            raise ValueError("Explainer not fitted yet!")
        
        # Calculate SHAP values
        self.shap_values = self.explainer.shap_values(X_instance)
        
        # For multi-class, get values for predicted class
        if isinstance(self.shap_values, list):
            # Multi-class case
            pred_class = np.argmax(self.model.predict_proba(X_instance)[0])
            shap_vals = self.shap_values[pred_class]
        else:
            # Binary case
            shap_vals = self.shap_values
        
        return shap_vals
    
    def plot_summary(self, X_test, class_names=None, max_display=10):
        """Plot SHAP summary plot"""
        if self.explainer is None:
            raise ValueError("Explainer not fitted yet!")
        
        # Calculate SHAP values for test set
        shap_values = self.explainer.shap_values(X_test)
        
        # Create summary plot
        plt.figure(figsize=(10, 8))
        
        if isinstance(shap_values, list):
            # Multi-class case - use first class
            shap.summary_plot(shap_values[0], X_test, 
                            feature_names=[f"Feature_{i}" for i in range(X_test.shape[1])],
                            class_names=class_names, max_display=max_display)
        else:
            # Binary case
            shap.summary_plot(shap_values, X_test,
                            feature_names=[f"Feature_{i}" for i in range(X_test.shape[1])],
                            class_names=class_names, max_display=max_display)
    
    def plot_force(self, X_instance, class_names=None):
        """Plot SHAP force plot"""
        if self.explainer is None:
            raise ValueError("Explainer not fitted yet!")
        
        # Get SHAP values for instance
        shap_vals = self.explain_instance(X_instance)
        
        # Create force plot
        if isinstance(self.shap_values, list):
            # Multi-class case
            pred_class = np.argmax(self.model.predict_proba(X_instance)[0])
            shap.force_plot(self.explainer.expected_value[pred_class], 
                           shap_vals, X_instance,
                           feature_names=[f"Feature_{i}" for i in range(X_instance.shape[1])],
                           matplotlib=True)
        else:
            # Binary case
            shap.force_plot(self.explainer.expected_value, shap_vals, X_instance,
                           feature_names=[f"Feature_{i}" for i in range(X_instance.shape[1])],
                           matplotlib=True)

class LIMEExplainer:
    """LIME (Local Interpretable Model-agnostic Explanations) for image explainability"""
    
    def __init__(self, model, class_names):
        self.model = model
        self.class_names = class_names
        self.explainer = None
        self._build_explainer()
    
    def _build_explainer(self):
        """Build LIME explainer for images"""
        self.explainer = lime_image.LimeImageExplainer()
    
    def explain_instance(self, image, top_labels=5, num_samples=1000):
        """Explain a single image instance"""
        # Define prediction function
        def predict_fn(images):
            # Preprocess images for model
            processed_images = []
            for img in images:
                # Convert to float32 and normalize if needed
                if img.max() > 1.0:
                    img = img / 255.0
                processed_images.append(img)
            
            processed_images = np.array(processed_images)
            
            # Get predictions
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(processed_images)
            else:
                predictions = self.model.predict_proba(processed_images)
            
            return predictions
        
        # Generate explanation
        explanation = self.explainer.explain_instance(
            image, 
            predict_fn, 
            top_labels=top_labels, 
            hide_color=0, 
            num_samples=num_samples
        )
        
        return explanation
    
    def visualize(self, image, explanation, positive_only=True, num_features=5, save_path=None):
        """Visualize LIME explanation"""
        # Get predicted class
        if hasattr(self.model, 'predict'):
            pred_probs = self.model.predict(image[np.newaxis, ...])
        else:
            pred_probs = self.model.predict_proba(image[np.newaxis, ...])
        
        pred_class = np.argmax(pred_probs)
        
        # Get explanation for predicted class
        temp, mask = explanation.get_image_and_mask(
            pred_class, 
            positive_only=positive_only, 
            num_features=num_features, 
            hide_rest=False
        )
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # LIME explanation
        axes[1].imshow(mark_boundaries(temp / 255.0, mask))
        axes[1].set_title(f'LIME Explanation\nPred: {self.class_names[pred_class]}')
        axes[1].axis('off')
        
        # Mask only
        axes[2].imshow(mask, cmap='gray')
        axes[2].set_title('Important Regions')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return temp, mask

class XAIWrapper:
    """Wrapper class for all XAI methods"""
    
    def __init__(self, cnn_model, ml_model, class_names):
        self.cnn_model = cnn_model
        self.ml_model = ml_model
        self.class_names = class_names
        
        # Initialize XAI methods
        self.grad_cam = GradCAM(cnn_model, class_names)
        self.shap_explainer = None
        self.lime_explainer = LIMEExplainer(cnn_model, class_names)
    
    def explain_image(self, image_path, save_dir=None):
        """Comprehensive image explanation using all methods"""
        # Load and preprocess image
        img = self._load_and_preprocess_image(image_path)
        
        # Get CNN prediction
        cnn_pred = self.cnn_model.predict(img[np.newaxis, ...])
        cnn_class_idx = np.argmax(cnn_pred)
        cnn_class = self.class_names[cnn_class_idx]
        cnn_prob = cnn_pred[0][cnn_class_idx]
        
        # Extract features for ML model
        features = self._extract_features(img[np.newaxis, ...])
        
        # Get ML prediction
        ml_pred = self.ml_model.predict_proba(features)
        ml_class_idx = np.argmax(ml_pred)
        ml_class = self.class_names[ml_class_idx]
        ml_prob = ml_pred[0][ml_class_idx]
        
        print(f"CNN Prediction: {cnn_class} ({cnn_prob:.4f})")
        print(f"ML Prediction: {ml_class} ({ml_prob:.4f})")
        
        # Grad-CAM visualization
        print("Generating Grad-CAM visualization...")
        grad_cam_path = None
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            grad_cam_path = os.path.join(save_dir, 'grad_cam.png')
        
        self.grad_cam.visualize(
            img[np.newaxis, ...], 
            "Unknown", 
            cnn_class, 
            cnn_prob,
            save_path=grad_cam_path
        )
        
        # LIME explanation
        print("Generating LIME explanation...")
        lime_path = None
        if save_dir:
            lime_path = os.path.join(save_dir, 'lime.png')
        
        explanation = self.lime_explainer.explain_instance(img)
        self.lime_explainer.visualize(img, explanation, save_path=lime_path)
        
        return {
            'cnn_prediction': cnn_class,
            'cnn_probability': cnn_prob,
            'ml_prediction': ml_class,
            'ml_probability': ml_prob,
            'grad_cam_path': grad_cam_path,
            'lime_path': lime_path
        }
    
    def _load_and_preprocess_image(self, image_path):
        """Load and preprocess image"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        return img
    
    def _extract_features(self, image):
        """Extract features using CNN"""
        # This would need to be implemented based on your CNN feature extraction
        # For now, return dummy features
        return np.random.random((1, 2048))  # Adjust based on your feature dimension
    
    def setup_shap(self, background_features):
        """Setup SHAP explainer with background data"""
        self.shap_explainer = SHAPExplainer(self.ml_model)
        self.shap_explainer.fit(background_features)
        print("SHAP explainer setup completed!")
    
    def explain_features(self, features, instance_idx=0):
        """Explain feature importance using SHAP"""
        if self.shap_explainer is None:
            raise ValueError("SHAP explainer not setup yet!")
        
        # Explain instance
        shap_vals = self.shap_explainer.explain_instance(features[instance_idx:instance_idx+1])
        
        # Plot force plot
        self.shap_explainer.plot_force(features[instance_idx])
        
        return shap_vals
