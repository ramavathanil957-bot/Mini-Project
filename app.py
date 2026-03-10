import gradio as gr
import numpy as np
import cv2
import os
from PIL import Image
import matplotlib.pyplot as plt

# Import our pipeline
from src.main_pipeline import SkinCancerDetectionPipeline

class SkinCancerApp:
    """Gradio interface for skin cancer detection"""
    
    def __init__(self, model_path=None):
        self.pipeline = None
        self.model_path = model_path
        self.load_model()
    
    def load_model(self):
        """Load the trained pipeline"""
        try:
            if self.model_path and os.path.exists(self.model_path):
                self.pipeline = SkinCancerDetectionPipeline()
                self.pipeline.load_pipeline(self.model_path)
                print("Model loaded successfully!")
            else:
                print("No trained model found. Please train the pipeline first.")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            self.pipeline = None
    
    def preprocess_image(self, image):
        """Preprocess uploaded image"""
        if isinstance(image, str):
            # If image is a file path
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            # If image is a numpy array
            img = image
        
        # Resize to expected input size
        img = cv2.resize(img, (224, 224))
        return img
    
    def predict_image(self, image):
        """Predict skin lesion type"""
        if self.pipeline is None:
            return {
                "error": "Model not loaded. Please train the pipeline first.",
                "confidence": 0.0
            }
        
        try:
            # Save image temporarily
            temp_path = "temp_image.jpg"
            if isinstance(image, np.ndarray):
                cv2.imwrite(temp_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            else:
                image.save(temp_path)
            
            # Make prediction
            result = self.pipeline.predict_single_image(temp_path, explain=False)
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return result
            
        except Exception as e:
            return {
                "error": f"Prediction failed: {str(e)}",
                "confidence": 0.0
            }
    
    def explain_image(self, image):
        """Generate explanation for image prediction"""
        if self.pipeline is None:
            return None, "Model not loaded. Please train the pipeline first."
        
        try:
            # Save image temporarily
            temp_path = "temp_image.jpg"
            if isinstance(image, np.ndarray):
                cv2.imwrite(temp_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            else:
                image.save(temp_path)
            
            # Make prediction with explanation
            result = self.pipeline.predict_single_image(temp_path, explain=True)
            
            # Load explanation images if available
            grad_cam_img = None
            lime_img = None
            
            if result.get('grad_cam_path') and os.path.exists(result['grad_cam_path']):
                grad_cam_img = Image.open(result['grad_cam_path'])
            
            if result.get('lime_path') and os.path.exists(result['lime_path']):
                lime_img = Image.open(result['lime_path'])
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            explanation_text = f"""
            **Prediction Results:**
            - CNN Prediction: {result.get('cnn_prediction', 'N/A')} ({result.get('cnn_probability', 0):.4f})
            - ML Prediction: {result.get('ml_prediction', 'N/A')} ({result.get('ml_probability', 0):.4f})
            
            **Explainable AI Visualizations:**
            - Grad-CAM: Shows which regions of the image influenced the CNN prediction
            - LIME: Highlights important features for the prediction
            """
            
            return (grad_cam_img, lime_img), explanation_text
            
        except Exception as e:
            return None, f"Explanation failed: {str(e)}"
    
    def create_interface(self):
        """Create Gradio interface"""
        
        # Custom CSS for better styling
        css = """
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .main-header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .prediction-box {
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .high-confidence {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
        }
        .medium-confidence {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
        }
        .low-confidence {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
        }
        """
        
        with gr.Blocks(css=css, title="Skin Cancer Detection System") as interface:
            
            # Header
            gr.HTML("""
            <div class="main-header">
                <h1>🔬 Explainable AI Skin Cancer Detection System</h1>
                <p>Advanced skin lesion classification using CNN, PSO, and Machine Learning with Explainable AI</p>
            </div>
            """)
            
            # Main content
            with gr.Row():
                with gr.Column(scale=1):
                    # Image upload
                    gr.Markdown("## 📸 Upload Skin Lesion Image")
                    image_input = gr.Image(
                        label="Select Image",
                        type="numpy",
                        height=300
                    )
                    
                    # Prediction button
                    predict_btn = gr.Button(
                        "🔍 Analyze Lesion",
                        variant="primary",
                        size="lg"
                    )
                    
                    # Explanation button
                    explain_btn = gr.Button(
                        "🧠 Generate Explanation",
                        variant="secondary",
                        size="lg"
                    )
                
                with gr.Column(scale=2):
                    # Results section
                    gr.Markdown("## 📊 Prediction Results")
                    prediction_output = gr.JSON(
                        label="Prediction Results",
                        visible=True
                    )
                    
                    # Confidence meter
                    confidence_output = gr.HTML(
                        label="Confidence Level"
                    )
            
            # Explanation section
            with gr.Row():
                gr.Markdown("## 🎯 Explainable AI Visualizations")
                
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Grad-CAM Heatmap")
                    grad_cam_output = gr.Image(
                        label="Grad-CAM Visualization",
                        height=250
                    )
                
                with gr.Column():
                    gr.Markdown("### LIME Explanation")
                    lime_output = gr.Image(
                        label="LIME Visualization",
                        height=250
                    )
            
            # Explanation text
            explanation_output = gr.Markdown(
                label="Detailed Explanation",
                visible=True
            )
            
            # Information section
            with gr.Accordion("ℹ️ About This System", open=False):
                gr.Markdown("""
                ### How It Works:
                1. **CNN Feature Extraction**: Uses Xception and EfficientNet models to extract deep features from skin lesion images
                2. **PSO Feature Selection**: Applies Particle Swarm Optimization to select the most important features
                3. **Machine Learning Classification**: Uses ensemble of classifiers for accurate prediction
                4. **Explainable AI**: Provides visual explanations using Grad-CAM and LIME
                
                ### Supported Lesion Types:
                - Melanoma
                - Melanocytic Nevus
                - Basal Cell Carcinoma
                - Benign Keratosis
                - Actinic Keratosis
                - Dermatofibroma
                - Vascular Lesion
                
                ### Disclaimer:
                This system is for research and educational purposes only. 
                Always consult a qualified dermatologist for medical diagnosis.
                """)
            
            # Event handlers
            def handle_predict(image):
                if image is None:
                    return {"error": "Please upload an image first."}, ""
                
                result = self.predict_image(image)
                
                # Create confidence HTML
                if "error" in result:
                    confidence_html = f'<div class="prediction-box low-confidence">❌ {result["error"]}</div>'
                else:
                    confidence = result.get("confidence", 0)
                    predicted_class = result.get("predicted_class", "Unknown")
                    
                    if confidence >= 0.8:
                        css_class = "high-confidence"
                        emoji = "✅"
                    elif confidence >= 0.6:
                        css_class = "medium-confidence"
                        emoji = "⚠️"
                    else:
                        css_class = "low-confidence"
                        emoji = "❓"
                    
                    confidence_html = f'''
                    <div class="prediction-box {css_class}">
                        <h3>{emoji} Prediction: {predicted_class}</h3>
                        <p><strong>Confidence:</strong> {confidence:.2%}</p>
                        <p><strong>All Probabilities:</strong></p>
                        <ul>
                    '''
                    
                    for lesion_type, prob in result.get("probabilities", {}).items():
                        confidence_html += f"<li>{lesion_type}: {prob:.2%}</li>"
                    
                    confidence_html += "</ul></div>"
                
                return result, confidence_html
            
            def handle_explain(image):
                if image is None:
                    return None, None, "Please upload an image first."
                
                (grad_cam_img, lime_img), explanation_text = self.explain_image(image)
                
                return grad_cam_img, lime_img, explanation_text
            
            # Connect events
            predict_btn.click(
                handle_predict,
                inputs=[image_input],
                outputs=[prediction_output, confidence_output]
            )
            
            explain_btn.click(
                handle_explain,
                inputs=[image_input],
                outputs=[grad_cam_output, lime_output, explanation_output]
            )
            
            # Also enable prediction on image upload
            image_input.change(
                handle_predict,
                inputs=[image_input],
                outputs=[prediction_output, confidence_output]
            )
        
        return interface

def create_demo_interface():
    """Create a demo interface for when no model is loaded"""
    
    css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .demo-notice {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 15px;
        border-radius: 10px;
        margin: 20px 0;
    }
    """
    
    with gr.Blocks(css=css, title="Skin Cancer Detection - Demo") as demo:
        
        gr.HTML("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; margin-bottom: 20px;">
            <h1>🔬 Explainable AI Skin Cancer Detection System</h1>
            <p>Demo Mode - Model Training Required</p>
        </div>
        """)
        
        gr.HTML("""
        <div class="demo-notice">
            <h3>⚠️ Demo Mode Notice</h3>
            <p>This is a demonstration interface. To use the full functionality:</p>
            <ol>
                <li>Download the HAM10000 dataset from <a href="https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000" target="_blank">Kaggle</a></li>
                <li>Run the training pipeline: <code>python train_model.py</code></li>
                <li>Restart this application with the trained model</li>
            </ol>
        </div>
        """)
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("## 📸 Upload Skin Lesion Image (Demo)")
                image_input = gr.Image(
                    label="Select Image",
                    type="numpy",
                    height=300
                )
                
                predict_btn = gr.Button(
                    "🔍 Analyze Lesion (Demo)",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column():
                gr.Markdown("## 📊 Demo Results")
                prediction_output = gr.JSON(
                    label="Sample Prediction Results",
                    value={
                        "predicted_class": "Melanocytic Nevus",
                        "confidence": 0.85,
                        "probabilities": {
                            "Melanocytic Nevus": 0.85,
                            "Melanoma": 0.10,
                            "Basal Cell Carcinoma": 0.03,
                            "Benign Keratosis": 0.02
                        }
                    }
                )
        
        gr.Markdown("## 🎯 System Architecture")
        gr.Image(
            "https://miro.medium.com/v2/resize:fit:1400/1*6V3g9t2Q6Z9X9k4o6Y5X2A.png",
            label="System Architecture Diagram",
            height=300
        )
        
        def demo_predict(image):
            """Demo prediction function"""
            if image is None:
                return {"error": "Please upload an image first."}
            
            # Simulate prediction with random results
            classes = [
                "Melanocytic Nevus",
                "Melanoma", 
                "Basal Cell Carcinoma",
                "Benign Keratosis",
                "Actinic Keratosis",
                "Dermatofibroma",
                "Vascular Lesion"
            ]
            
            # Generate random probabilities
            probs = np.random.random(len(classes))
            probs = probs / probs.sum()  # Normalize
            
            predicted_idx = np.argmax(probs)
            
            result = {
                "predicted_class": classes[predicted_idx],
                "confidence": float(probs[predicted_idx]),
                "probabilities": {classes[i]: float(probs[i]) for i in range(len(classes))}
            }
            
            return result
        
        predict_btn.click(
            demo_predict,
            inputs=[image_input],
            outputs=[prediction_output]
        )
    
    return demo

def main():
    """Main function to launch the Gradio app"""
    
    # Check if trained model exists
    model_path = "models/trained_pipeline"
    
    if os.path.exists(model_path):
        print("Loading trained model...")
        app = SkinCancerApp(model_path)
        interface = app.create_interface()
    else:
        print("No trained model found. Running in demo mode...")
        interface = create_demo_interface()
    
    # Launch the interface
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        debug=True
    )

if __name__ == "__main__":
    main()
