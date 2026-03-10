import gradio as gr
import joblib
import cv2
import numpy as np
from PIL import Image

# Load model
model_data = joblib.load("models/simple_model.pkl")
model = model_data['model']
label_encoder = model_data['label_encoder']
class_names = model_data['class_names']

def extract_features(img):
    """Extract features from uploaded image"""
    # Convert to numpy array
    if isinstance(img, Image.Image):
        img_array = np.array(img)
    else:
        img_array = img
    
    # Resize to 128x128
    img_array = cv2.resize(img_array, (128, 128))
    
    # Extract same features as training
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    feature_vector = []
    
    # Color statistics
    for channel in range(3):
        channel_data = img_array[:, :, channel]
        feature_vector.extend([
            np.mean(channel_data),
            np.std(channel_data),
            np.min(channel_data),
            np.max(channel_data)
        ])
    
    # Texture features
    feature_vector.extend([
        np.mean(gray),
        np.std(gray),
        np.percentile(gray, 25),
        np.percentile(gray, 75)
    ])
    
    # Shape features
    contours, _ = cv2.findContours((gray < 200).astype(np.uint8), 
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
        else:
            circularity = 0
    else:
        area = 0
        circularity = 0
    
    feature_vector.extend([area, circularity])
    
    # Histogram
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
    feature_vector.extend(hist.flatten())
    
    return np.array([feature_vector])

def predict_image(img):
    """Predict skin lesion type"""
    try:
        # Extract features
        features = extract_features(img)
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        # Get results
        predicted_class = class_names[prediction]
        confidence = probabilities[prediction]
        
        # Format results
        result = {
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "probabilities": {
                class_names[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            }
        }
        
        return result
        
    except Exception as e:
        return {"error": str(e), "confidence": 0.0}

# Create interface
iface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload Skin Lesion Image"),
    outputs=gr.JSON(label="Prediction Results"),
    title="Simple Skin Cancer Detection",
    description="Upload a skin lesion image for classification. This is a simplified model for demonstration."
)

if __name__ == "__main__":
    iface.launch()