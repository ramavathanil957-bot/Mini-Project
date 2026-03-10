import gradio as gr
import joblib
import cv2
import numpy as np
from PIL import Image
import traceback
import os
import json
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score
)

# Global variables
model = None
class_names = ['Error loading model']
feature_shape = 34

def initialize_model():
    """Initialize model with comprehensive error handling"""
    global model, class_names, feature_shape
    try:
        print("Loading model...")
        model_data = joblib.load("models/simple_model.pkl")
        model = model_data['model']
        label_encoder = model_data['label_encoder']
        class_names = model_data['class_names']
        feature_shape = model_data['feature_shape']
        print(f"✅ Model loaded successfully with {len(class_names)} classes")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        model = None
        class_names = ['Error loading model']
        return False

def safe_extract_features(img):
    """Extract features with maximum error handling"""
    try:
        if img is None:
            raise ValueError("No image provided")
        
        print(f"Processing image: type={type(img)}")
        
        # Convert to numpy array
        if isinstance(img, str):
            # If it's a file path
            img_array = cv2.imread(img)
            if img_array is None:
                raise ValueError(f"Could not read image from path: {img}")
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        elif isinstance(img, Image.Image):
            # If it's a PIL Image
            img_array = np.array(img)
            print(f"PIL Image shape: {img_array.shape}")
        elif isinstance(img, np.ndarray):
            # If it's already a numpy array
            img_array = img.copy()
            print(f"NumPy array shape: {img_array.shape}")
        else:
            raise ValueError(f"Unsupported image type: {type(img)}")
        
        # Handle different image formats
        if len(img_array.shape) == 2:
            # Grayscale to RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            print("Converted grayscale to RGB")
        elif img_array.shape[2] == 4:
            # RGBA to RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            print("Converted RGBA to RGB")
        elif img_array.shape[2] == 3:
            # Already RGB - good to go
            pass
        else:
            raise ValueError(f"Unexpected number of channels: {img_array.shape[2]}")
        
        # Resize to standard size
        try:
            img_array = cv2.resize(img_array, (128, 128))
            print(f"Resized to: {img_array.shape}")
        except Exception as e:
            raise ValueError(f"Resize failed: {e}")
        
        # Extract features
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        feature_vector = []
        
        # 1. Color statistics (12 features)
        for channel in range(3):
            channel_data = img_array[:, :, channel]
            feature_vector.extend([
                float(np.mean(channel_data)),
                float(np.std(channel_data)),
                float(np.min(channel_data)),
                float(np.max(channel_data))
            ])
        
        # 2. Texture features (4 features)
        feature_vector.extend([
            float(np.mean(gray)),
            float(np.std(gray)),
            float(np.percentile(gray, 25)),
            float(np.percentile(gray, 75))
        ])
        
        # 3. Shape features (2 features)
        try:
            binary_img = (gray < 200).astype(np.uint8)
            contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(largest_contour))
                perimeter = float(cv2.arcLength(largest_contour, True))
                circularity = float(4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
            else:
                area, circularity = 0.0, 0.0
        except:
            area, circularity = 0.0, 0.0
        
        feature_vector.extend([area, circularity])
        
        # 4. Histogram features (16 features)
        try:
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
            feature_vector.extend([float(x) for x in hist.flatten()])
        except:
            feature_vector.extend([0.0] * 16)
        
        # Ensure correct feature count
        if len(feature_vector) != feature_shape:
            print(f"Feature count mismatch: {len(feature_vector)} vs {feature_shape}")
            if len(feature_vector) < feature_shape:
                feature_vector.extend([0.0] * (feature_shape - len(feature_vector)))
            else:
                feature_vector = feature_vector[:feature_shape]
        
        print(f"✅ Features extracted successfully: {len(feature_vector)} features")
        return np.array([feature_vector])
        
    except Exception as e:
        print(f"❌ Feature extraction error: {e}")
        traceback.print_exc()
        return None

def safe_predict(img):
    """Predict with comprehensive error handling"""
    try:
        if model is None:
            return {
                "error": "Model not loaded",
                "message": "Please train the model first using: python train_simple.py"
            }
        
        if img is None:
            return {
                "error": "No image provided",
                "message": "Please upload an image first"
            }
        
        print("Starting prediction...")
        
        # Extract features
        features = safe_extract_features(img)
        if features is None:
            return {
                "error": "Feature extraction failed",
                "message": "Could not extract features from the image. Try a different image."
            }
        
        # Make prediction
        try:
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
        except Exception as e:
            return {
                "error": "Prediction failed",
                "message": f"Model prediction error: {str(e)}"
            }
        
        # Format results
        predicted_class = class_names[prediction]
        confidence = float(probabilities[prediction])
        
        # Create probabilities dict with string keys
        probabilities_dict = {}
        for i, prob in enumerate(probabilities):
            class_name = class_names[i]
            probabilities_dict[str(class_name)] = float(prob)
        
        result = {
            "success": True,
            "prediction": str(predicted_class),
            "confidence": confidence,
            "probabilities": probabilities_dict,
            "message": f"Successfully classified as {predicted_class}"
        }
        
        print(f"✅ Prediction successful: {predicted_class} ({confidence:.4f})")
        return result
        
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        print(f"❌ {error_msg}")
        traceback.print_exc()
        return {
            "error": error_msg,
            "message": "An unexpected error occurred during prediction"
        }

def calculate_model_metrics():
    """Calculate comprehensive model metrics"""
    try:
        if model is None:
            return {"error": "Model not loaded"}
        
        # Load test data
        metadata_path = "data/simple_dataset/metadata.csv"
        if not os.path.exists(metadata_path):
            return {"error": "Test data not found"}
        
        import pandas as pd
        from sklearn.preprocessing import LabelEncoder
        
        metadata_df = pd.read_csv(metadata_path)
        
        # Process a small sample for metrics
        images = []
        labels = []
        max_samples = 15  # Limit for speed
        
        for i, (_, row) in enumerate(metadata_df.iterrows()):
            if i >= max_samples:
                break
            
            img_path = f"data/simple_dataset/{row['image_id']}.jpg"
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    labels.append(row['lesion_type'])
        
        if len(images) < 2:
            return {"error": "Not enough test images"}
        
        # Extract features
        X = []
        for img in images:
            features = safe_extract_features(img)
            if features is not None:
                X.append(features[0])
        
        if len(X) < 2:
            return {"error": "Could not extract features from test images"}
        
        X = np.array(X)
        
        # Encode labels
        le = LabelEncoder()
        y_true = le.fit_transform(labels[:len(X)])
        
        # Make predictions
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)
        
        # Calculate metrics with string keys
        metrics = {
            "overall_metrics": {
                "Precision": float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
                "Recall": float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
                "F1-Score": float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
                "Balanced Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "Matthews Correlation Coefficient": float(matthews_corrcoef(y_true, y_pred)),
                "Cohen's Kappa": float(cohen_kappa_score(y_true, y_pred))
            },
            "sample_info": {
                "total_samples": int(len(X)),
                "classes_tested": [str(cls) for cls in le.classes_]
            }
        }
        
        # Add per-class metrics
        per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics["per_class_metrics"] = {}
        for i, class_name in enumerate(le.classes_):
            if i < len(per_class_precision):
                metrics["per_class_metrics"][str(class_name)] = {
                    "Precision": float(per_class_precision[i]),
                    "Recall": float(per_class_recall[i]),
                    "F1-Score": float(per_class_f1[i])
                }
        
        return metrics
        
    except Exception as e:
        print(f"Metrics calculation error: {e}")
        return {"error": f"Metrics calculation failed: {str(e)}"}

def create_demo_image():
    """Create a reliable demo image"""
    try:
        # Create a simple synthetic lesion
        img = np.full((128, 128, 3), [240, 200, 180], dtype=np.uint8)
        
        # Add a brown circular lesion
        cv2.circle(img, (64, 64), 20, (139, 69, 19), -1)
        
        # Add some texture
        noise = np.random.normal(0, 3, (128, 128, 3))
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img)
    except Exception as e:
        print(f"Demo image creation failed: {e}")
        # Return a simple colored square as fallback
        return Image.fromarray(np.full((128, 128, 3), [200, 150, 100], dtype=np.uint8))

def format_output(result):
    """Format output for display with string keys only"""
    if "error" in result:
        return {
            "status": "error",
            "error": str(result.get("error", "Unknown error")),
            "message": str(result.get("message", "No message available"))
        }
    else:
        # Ensure all keys are strings and values are JSON serializable
        formatted = {
            "status": "success",
            "prediction": str(result.get("prediction", "Unknown")),
            "confidence": float(result.get("confidence", 0.0)),
            "message": str(result.get("message", "Prediction completed"))
        }
        
        # Handle probabilities dict
        if "probabilities" in result:
            probs = result["probabilities"]
            if isinstance(probs, dict):
                formatted["probabilities"] = {str(k): float(v) for k, v in probs.items()}
        
        return formatted

# Initialize model
model_loaded = initialize_model()

# Create robust interface
with gr.Blocks(title="Robust Skin Cancer Detection") as iface:
    gr.Markdown("""
    # 🏥 Robust Skin Cancer Detection System
    Upload a skin lesion image for AI-powered classification.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📸 Image Upload")
            image_input = gr.Image(
                type="pil", 
                label="Upload Skin Lesion Image",
                height=250
            )
            
            with gr.Row():
                demo_btn = gr.Button("📷 Demo Image", size="sm")
                clear_btn = gr.Button("🗑️ Clear", size="sm")
            
            predict_btn = gr.Button("🔍 Analyze Lesion", variant="primary", size="lg")
            
            # Model status
            status_text = gr.Textbox(
                value=f"Model Status: {'✅ Loaded' if model_loaded else '❌ Not Loaded'}",
                label="Model Status",
                interactive=False
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 📊 Results")
            output = gr.JSON(
                label="Analysis Results",
                visible=True
            )
            
            # Metrics button
            metrics_btn = gr.Button("📈 Show Model Metrics", variant="secondary")
            metrics_output = gr.JSON(
                label="Model Performance Metrics",
                visible=True
            )
    
    # Demo section
    gr.Markdown("### 🎯 Quick Test")
    gr.Markdown("Click 'Demo Image' to test with a synthetic lesion, or upload your own image.")
    
    # Help section
    with gr.Accordion("❓ Help & Troubleshooting", open=False):
        gr.Markdown("""
        **Common Issues & Solutions:**
        
        1. **"Model not loaded"** - Run `python train_simple.py` first
        2. **"Feature extraction failed"** - Try a different image format (JPG, PNG)
        3. **"No image provided"** - Make sure to upload an image before clicking Analyze
        4. **Upload errors** - Try clearing and re-uploading the image
        
        **Supported Formats:** JPG, PNG, BMP
        **Recommended Size:** Any size (will be auto-resized)
        
        **What this system does:**
        - Analyzes skin lesion images using AI
        - Classifies into 7 lesion types
        - Provides confidence scores
        - Shows model performance metrics
        """)
    
    # Event handlers with error handling
    def handle_predict(img):
        try:
            if img is None:
                return format_output({
                    "error": "No image provided",
                    "message": "Please upload an image first"
                })
            
            result = safe_predict(img)
            return format_output(result)
            
        except Exception as e:
            return format_output({
                "error": f"Handler error: {str(e)}",
                "message": "An unexpected error occurred"
            })
    
    def handle_demo():
        try:
            demo_img = create_demo_image()
            return demo_img, format_output({
                "success": True,
                "prediction": "Demo Mode",
                "confidence": 0.0,
                "message": "Demo image loaded. Click 'Analyze Lesion' to test."
            })
        except Exception as e:
            return None, format_output({
                "error": f"Demo error: {str(e)}",
                "message": "Could not load demo image"
            })
    
    def handle_clear():
        return None, format_output({
            "success": True,
            "prediction": "Ready",
            "confidence": 0.0,
            "message": "Interface cleared. Ready for new image."
        })
    
    def handle_metrics():
        try:
            metrics = calculate_model_metrics()
            return format_output(metrics)
        except Exception as e:
            return format_output({
                "error": f"Metrics error: {str(e)}",
                "message": "Could not calculate metrics"
            })
    
    # Connect events
    predict_btn.click(
        handle_predict,
        inputs=[image_input],
        outputs=[output]
    )
    
    demo_btn.click(
        handle_demo,
        outputs=[image_input, output]
    )
    
    clear_btn.click(
        handle_clear,
        outputs=[image_input, output]
    )
    
    metrics_btn.click(
        handle_metrics,
        outputs=[metrics_output]
    )
    
    # Also predict on image change
    image_input.change(
        handle_predict,
        inputs=[image_input],
        outputs=[output]
    )

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 STARTING ROBUST SKIN CANCER DETECTION APP")
    print("=" * 60)
    print(f"Model Status: {'✅ Loaded' if model_loaded else '❌ Not Loaded'}")
    print(f"Classes: {class_names if model_loaded else 'N/A'}")
    print("Features: Color, Texture, Shape, Histogram")
    print("Metrics: Precision, Recall, F1, Balanced Accuracy, MCC, Kappa")
    print("=" * 60)
    
    # Try to launch on different ports
    ports_to_try = [7860, 7861, 7862, 7863, 7864, 8080, 5000]
    
    for port in ports_to_try:
        try:
            print(f"🌐 Trying to launch on port {port}...")
            iface.launch(
                server_name="127.0.0.1",
                server_port=port,
                share=False,
                debug=False,
                quiet=False,
                show_error=True
            )
            print(f"✅ Successfully launched on port {port}")
            break
        except Exception as e:
            print(f"❌ Port {port} failed: {e}")
            if port == ports_to_try[-1]:
                print("❌ All ports failed. Please check if another app is using these ports.")
                print("💡 Try closing other web applications and restart this app.")
            continue
