import gradio as gr
import joblib
import cv2
import numpy as np
from PIL import Image
import traceback
import os

# Load model with error handling
try:
    model_data = joblib.load("models/simple_model.pkl")
    model = model_data['model']
    label_encoder = model_data['label_encoder']
    class_names = model_data['class_names']
    feature_shape = model_data['feature_shape']
    print(f"Model loaded successfully with {len(class_names)} classes")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    class_names = ['Error loading model']

def extract_features(img):
    """Extract features from uploaded image"""
    try:
        # Convert to numpy array
        if isinstance(img, Image.Image):
            img_array = np.array(img)
        else:
            img_array = img
        
        # Ensure image has 3 channels
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
        # Resize to 128x128
        img_array = cv2.resize(img_array, (128, 128))
        
        # Extract same features as training
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        feature_vector = []
        
        # 1. Color statistics (3 channels * 4 features = 12)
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
            contours, _ = cv2.findContours((gray < 200).astype(np.uint8), 
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(largest_contour))
                perimeter = float(cv2.arcLength(largest_contour, True))
                if perimeter > 0:
                    circularity = float(4 * np.pi * area / (perimeter ** 2))
                else:
                    circularity = 0.0
            else:
                area = 0.0
                circularity = 0.0
        except:
            area = 0.0
            circularity = 0.0
        
        feature_vector.extend([area, circularity])
        
        # 4. Histogram features (16 features)
        try:
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
            feature_vector.extend([float(x) for x in hist.flatten()])
        except:
            feature_vector.extend([0.0] * 16)
        
        # Ensure we have exactly the right number of features
        if len(feature_vector) != feature_shape:
            print(f"Feature count mismatch: got {len(feature_vector)}, expected {feature_shape}")
            # Pad or truncate to match expected shape
            if len(feature_vector) < feature_shape:
                feature_vector.extend([0.0] * (feature_shape - len(feature_vector)))
            else:
                feature_vector = feature_vector[:feature_shape]
        
        return np.array([feature_vector])
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        traceback.print_exc()
        return None

def predict_image(img):
    """Predict skin lesion type"""
    try:
        if model is None:
            return {"error": "Model not loaded properly", "confidence": 0.0}
        
        if img is None:
            return {"error": "No image provided", "confidence": 0.0}
        
        print(f"Processing image: {type(img)}, shape: {getattr(img, 'shape', 'N/A')}")
        
        # Extract features
        features = extract_features(img)
        
        if features is None:
            return {"error": "Failed to extract features", "confidence": 0.0}
        
        print(f"Features extracted: {features.shape}")
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        # Get results
        predicted_class = class_names[prediction]
        confidence = float(probabilities[prediction])
        
        # Format results
        result = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": {
                class_names[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            }
        }
        
        print(f"Prediction successful: {predicted_class} ({confidence:.4f})")
        return result
        
    except Exception as e:
        error_msg = f"Prediction failed: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return {"error": error_msg, "confidence": 0.0}

def create_demo_image():
    """Create a demo skin lesion image for testing"""
    # Create a simple synthetic lesion
    img = np.full((128, 128, 3), [240, 200, 180], dtype=np.uint8)
    
    # Add a brown circular lesion (nevus)
    cv2.circle(img, (64, 64), 20, (139, 69, 19), -1)
    
    # Add some noise
    noise = np.random.normal(0, 5, (128, 128, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img)

# Create demo image
demo_img = create_demo_image()

# Create interface with better error handling
with gr.Blocks(title="Skin Cancer Detection System") as iface:
    gr.Markdown("""
    # 🏥 Skin Cancer Detection System
    Upload a skin lesion image for classification using our trained AI model.
    """)
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                type="pil", 
                label="Upload Skin Lesion Image",
                height=300
            )
            
            # Add demo image button
            demo_btn = gr.Button("📷 Use Demo Image", size="sm")
            
            predict_btn = gr.Button("🔍 Analyze Lesion", variant="primary", size="lg")
        
        with gr.Column():
            output = gr.JSON(
                label="Prediction Results",
                visible=True
            )
    
    # Example section
    gr.Markdown("### 📸 Example Images")
    gr.Examples(
        examples=[[demo_img]],
        inputs=[image_input],
        outputs=[output],
        fn=predict_image,
        cache_examples=False
    )
    
    # Information section
    with gr.Accordion("ℹ️ Information", open=False):
        gr.Markdown("""
        **How it works:**
        1. Upload a skin lesion image
        2. AI extracts visual features (color, texture, shape)
        3. Random Forest classifies the lesion type
        4. Get prediction with confidence scores
        
        **Supported Lesion Types:**
        - Melanocytic Nevus (common moles)
        - Melanoma (skin cancer)
        - Basal Cell Carcinoma
        - Benign Keratosis
        - Actinic Keratosis
        - Dermatofibroma
        - Vascular Lesion
        
        **⚠️ Disclaimer:** This is for educational purposes only. 
        Always consult a dermatologist for medical diagnosis.
        """)
    
    # Event handlers
    def handle_predict(img):
        if img is None:
            return {"error": "Please upload an image first", "confidence": 0.0}
        return predict_image(img)
    
    def load_demo():
        return demo_img
    
    # Connect events
    predict_btn.click(
        handle_predict,
        inputs=[image_input],
        outputs=[output]
    )
    
    demo_btn.click(
        load_demo,
        outputs=[image_input]
    )
    
    # Also enable prediction on image upload
    image_input.change(
        handle_predict,
        inputs=[image_input],
        outputs=[output]
    )

if __name__ == "__main__":
    print("Starting Skin Cancer Detection Web App...")
    print(f"Model status: {'Loaded' if model is not None else 'Not loaded'}")
    print(f"Classes: {class_names if model else 'N/A'}")
    
    # Try different ports
    for port in [7862, 7863, 7864, 7865, 8080, 5000]:
        try:
            print(f"Trying port {port}...")
            iface.launch(
                server_name="127.0.0.1",  # Use localhost instead of 0.0.0.0
                server_port=port,
                share=False,
                debug=False,  # Disable debug to reduce issues
                quiet=False
            )
            break
        except OSError as e:
            print(f"Port {port} not available: {e}")
            continue
