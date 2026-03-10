import gradio as gr
import joblib
import cv2
import numpy as np
from PIL import Image
import traceback
import os
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix, classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt
import io
import base64

# Load model with error handling
try:
    model_data = joblib.load("models/simple_model.pkl")
    model = model_data['model']
    label_encoder = model_data['label_encoder']
    class_names = model_data['class_names']
    feature_shape = model_data['feature_shape']
    
    # Load test data for metrics calculation
    import pandas as pd
    test_metadata = pd.read_csv("data/simple_dataset/metadata.csv")
    print(f"Model loaded successfully with {len(class_names)} classes")
    print(f"Test data available: {len(test_metadata)} samples")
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
            if len(feature_vector) < feature_shape:
                feature_vector.extend([0.0] * (feature_shape - len(feature_vector)))
            else:
                feature_vector = feature_vector[:feature_shape]
        
        return np.array([feature_vector])
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def calculate_comprehensive_metrics(y_true, y_pred, y_prob):
    """Calculate all comprehensive metrics"""
    try:
        # Basic metrics
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Create metrics dictionary
        metrics = {
            "overall_metrics": {
                "Precision": float(precision),
                "Recall": float(recall),
                "F1-Score": float(f1),
                "Balanced Accuracy": float(balanced_acc),
                "Matthews Correlation Coefficient": float(mcc),
                "Cohen's Kappa": float(kappa)
            },
            "per_class_metrics": {}
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(class_names):
            if i < len(precision_per_class):
                metrics["per_class_metrics"][class_name] = {
                    "Precision": float(precision_per_class[i]),
                    "Recall": float(recall_per_class[i]),
                    "F1-Score": float(f1_per_class[i])
                }
        
        return metrics
        
    except Exception as e:
        print(f"Error calculating metrics: {e}")
        return {"error": str(e)}

def get_model_performance_summary():
    """Get comprehensive model performance summary"""
    try:
        # Load test data and calculate predictions
        import pandas as pd
        from sklearn.model_selection import train_test_split
        
        # Load metadata
        metadata_df = pd.read_csv("data/simple_dataset/metadata.csv")
        
        # Load images and extract features (sample subset for speed)
        images = []
        labels = []
        
        for i, (_, row) in enumerate(metadata_df.iterrows()):
            if i >= 20:  # Limit to 20 samples for speed
                break
            img_path = f"data/simple_dataset/{row['image_id']}.jpg"
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    labels.append(row['lesion_type'])
        
        if len(images) == 0:
            return {"error": "No test images found"}
        
        # Extract features
        X = []
        for img in images:
            features = extract_features(img)
            if features is not None:
                X.append(features[0])
        
        X = np.array(X)
        
        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_true = le.fit_transform(labels[:len(X)])
        
        # Make predictions
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)
        
        # Calculate comprehensive metrics
        metrics = calculate_comprehensive_metrics(y_true, y_pred, y_prob)
        
        # Add confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create confusion matrix plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot to base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        plot_data = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        metrics["confusion_matrix_plot"] = f"data:image/png;base64,{plot_data}"
        
        # Add sample size info
        metrics["sample_info"] = {
            "total_samples": len(X),
            "classes_tested": list(le.classes_)
        }
        
        return metrics
        
    except Exception as e:
        print(f"Error getting performance summary: {e}")
        traceback.print_exc()
        return {"error": str(e)}

def predict_image_with_metrics(img):
    """Predict skin lesion type with comprehensive metrics"""
    try:
        if model is None:
            return {"error": "Model not loaded properly"}
        
        if img is None:
            return {"error": "No image provided"}
        
        # Extract features
        features = extract_features(img)
        
        if features is None:
            return {"error": "Failed to extract features"}
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        # Get results
        predicted_class = class_names[prediction]
        confidence = float(probabilities[prediction])
        
        # Format results with all metrics
        result = {
            "prediction": {
                "predicted_class": predicted_class,
                "confidence": confidence,
                "probabilities": {
                    class_names[i]: float(prob) 
                    for i, prob in enumerate(probabilities)
                }
            },
            "model_performance": get_model_performance_summary()
        }
        
        return result
        
    except Exception as e:
        error_msg = f"Prediction failed: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return {"error": error_msg}

def create_demo_image():
    """Create a demo skin lesion image for testing"""
    img = np.full((128, 128, 3), [240, 200, 180], dtype=np.uint8)
    cv2.circle(img, (64, 64), 20, (139, 69, 19), -1)
    noise = np.random.normal(0, 5, (128, 128, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img)

# Create demo image
demo_img = create_demo_image()

# Create enhanced interface
with gr.Blocks(title="Enhanced Skin Cancer Detection System") as iface:
    gr.Markdown("""
    # 🏥 Enhanced Skin Cancer Detection System
    Upload a skin lesion image for classification with comprehensive performance metrics.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil", 
                label="Upload Skin Lesion Image",
                height=300
            )
            
            demo_btn = gr.Button("📷 Use Demo Image", size="sm")
            predict_btn = gr.Button("🔍 Analyze Lesion", variant="primary", size="lg")
            
            # Add model performance button
            performance_btn = gr.Button("📊 Show Model Performance", variant="secondary", size="sm")
        
        with gr.Column(scale=2):
            with gr.Tab("Prediction Results"):
                prediction_output = gr.JSON(
                    label="Prediction Results",
                    visible=True
                )
            
            with gr.Tab("Performance Metrics"):
                metrics_output = gr.JSON(
                    label="Comprehensive Metrics",
                    visible=True
                )
                
                # Add confusion matrix display
                confusion_matrix_img = gr.Image(
                    label="Confusion Matrix",
                    height=300
                )
    
    # Example section
    gr.Markdown("### 📸 Example Images")
    gr.Examples(
        examples=[[demo_img]],
        inputs=[image_input],
        outputs=[prediction_output, metrics_output, confusion_matrix_img],
        fn=predict_image_with_metrics,
        cache_examples=False
    )
    
    # Information section
    with gr.Accordion("📊 Metrics Explanation", open=False):
        gr.Markdown("""
        **Performance Metrics Explained:**
        
        **Overall Metrics:**
        - **Precision**: proportion of predicted positive cases that are actually positive
        - **Recall**: proportion of actual positive cases that are correctly identified
        - **F1-Score**: harmonic mean of precision and recall
        - **Balanced Accuracy**: average recall across all classes
        - **Matthews Correlation Coefficient**: correlation between predicted and actual classifications
        - **Cohen's Kappa**: agreement between predicted and actual classifications
        
        **Per-Class Metrics:**
        Same metrics calculated individually for each lesion type.
        
        **Confusion Matrix:**
        Shows actual vs predicted classifications for each class.
        """)
    
    # Event handlers
    def handle_predict(img):
        if img is None:
            return {"error": "Please upload an image first"}, {"error": "No image provided"}, None
        
        result = predict_image_with_metrics(img)
        
        # Extract different parts for different outputs
        prediction_part = result.get("prediction", result)
        metrics_part = result.get("model_performance", {"error": "No performance data"})
        
        # Handle confusion matrix
        cm_img = None
        if "confusion_matrix_plot" in metrics_part:
            # Convert base64 to image for display
            import base64
            from io import BytesIO
            
            try:
                image_data = base64.b64decode(metrics_part["confusion_matrix_plot"].split(',')[1])
                cm_img = Image.open(BytesIO(image_data))
            except:
                cm_img = None
        
        return prediction_part, metrics_part, cm_img
    
    def show_performance():
        """Show model performance without image"""
        metrics = get_model_performance_summary()
        
        # Handle confusion matrix
        cm_img = None
        if "confusion_matrix_plot" in metrics:
            try:
                import base64
                from io import BytesIO
                image_data = base64.b64decode(metrics["confusion_matrix_plot"].split(',')[1])
                cm_img = Image.open(BytesIO(image_data))
            except:
                cm_img = None
        
        return {"info": "Model performance loaded"}, metrics, cm_img
    
    def load_demo():
        return demo_img
    
    # Connect events
    predict_btn.click(
        handle_predict,
        inputs=[image_input],
        outputs=[prediction_output, metrics_output, confusion_matrix_img]
    )
    
    performance_btn.click(
        show_performance,
        outputs=[prediction_output, metrics_output, confusion_matrix_img]
    )
    
    demo_btn.click(
        load_demo,
        outputs=[image_input]
    )
    
    # Also enable prediction on image upload
    image_input.change(
        handle_predict,
        inputs=[image_input],
        outputs=[prediction_output, metrics_output, confusion_matrix_img]
    )

if __name__ == "__main__":
    print("Starting Enhanced Skin Cancer Detection Web App...")
    print(f"Model status: {'Loaded' if model is not None else 'Not loaded'}")
    print(f"Classes: {class_names if model else 'N/A'}")
    
    # Try different ports
    for port in [7862, 7863, 7864, 7865, 8080, 5000]:
        try:
            print(f"Trying port {port}...")
            iface.launch(
                server_name="127.0.0.1",
                server_port=port,
                share=False,
                debug=False,
                quiet=False
            )
            break
        except OSError as e:
            print(f"Port {port} not available: {e}")
            continue
