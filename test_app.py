import gradio as gr
import joblib
import numpy as np
from PIL import Image

# Quick test
print("Testing model loading...")
try:
    model_data = joblib.load("models/simple_model.pkl")
    print(f"✅ Model loaded with {len(model_data['class_names'])} classes")
    print(f"Classes: {list(model_data['class_names'])}")
except Exception as e:
    print(f"❌ Model loading failed: {e}")
    exit()

def simple_predict(img):
    """Simple prediction function"""
    if img is None:
        return "Please upload an image"
    
    # Create dummy prediction for testing
    return {
        "status": "working",
        "image_shape": getattr(img, 'shape', 'PIL Image'),
        "message": "Image received successfully!"
    }

# Create simple interface
iface = gr.Interface(
    fn=simple_predict,
    inputs=gr.Image(type="pil", label="Test Upload"),
    outputs=gr.JSON(label="Test Result"),
    title="Upload Test",
    description="Test image upload functionality"
)

if __name__ == "__main__":
    print("Starting test app on port 7880...")
    iface.launch(server_port=7880, share=False)
