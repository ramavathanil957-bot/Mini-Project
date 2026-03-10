import streamlit as st
import joblib
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix
)
import os

# Configure page
st.set_page_config(
    page_title="Skin Cancer Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model
@st.cache_resource
def load_model():
    try:
        model_data = joblib.load("models/simple_model.pkl")
        return {
            'model': model_data['model'],
            'class_names': model_data['class_names'],
            'feature_shape': model_data['feature_shape'],
            'loaded': True
        }
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return {
            'model': None,
            'class_names': ['Error loading model'],
            'feature_shape': 34,
            'loaded': False
        }

model_info = load_model()
model = model_info['model']
class_names = model_info['class_names']
feature_shape = model_info['feature_shape']

def extract_features(img):
    """Extract features from image"""
    try:
        if img is None:
            return None
        
        # Convert to numpy array
        if isinstance(img, Image.Image):
            img_array = np.array(img)
        else:
            img_array = img
        
        # Handle different formats
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
        # Resize
        img_array = cv2.resize(img_array, (128, 128))
        
        # Extract features
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        feature_vector = []
        
        # Color statistics (12 features)
        for channel in range(3):
            channel_data = img_array[:, :, channel]
            feature_vector.extend([
                float(np.mean(channel_data)),
                float(np.std(channel_data)),
                float(np.min(channel_data)),
                float(np.max(channel_data))
            ])
        
        # Texture features (4 features)
        feature_vector.extend([
            float(np.mean(gray)),
            float(np.std(gray)),
            float(np.percentile(gray, 25)),
            float(np.percentile(gray, 75))
        ])
        
        # Shape features (2 features)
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
        
        # Histogram features (16 features)
        try:
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
            feature_vector.extend([float(x) for x in hist.flatten()])
        except:
            feature_vector.extend([0.0] * 16)
        
        # Ensure correct feature count
        if len(feature_vector) != feature_shape:
            if len(feature_vector) < feature_shape:
                feature_vector.extend([0.0] * (feature_shape - len(feature_vector)))
            else:
                feature_vector = feature_vector[:feature_shape]
        
        return np.array([feature_vector])
        
    except Exception as e:
        st.error(f"Feature extraction error: {e}")
        return None

def predict_image(img):
    """Predict image class"""
    try:
        if model is None:
            return None, "Model not loaded"
        
        features = extract_features(img)
        if features is None:
            return None, "Feature extraction failed"
        
        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        predicted_class = class_names[prediction]
        confidence = float(probabilities[prediction])
        
        results = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
        }
        
        return results, "Success"
        
    except Exception as e:
        return None, f"Prediction failed: {str(e)}"

def calculate_metrics():
    """Calculate model metrics"""
    try:
        if model is None:
            return None, "Model not loaded"
        
        # Load test data
        metadata_path = "data/simple_dataset/metadata.csv"
        if not os.path.exists(metadata_path):
            return None, "Test data not found"
        
        metadata_df = pd.read_csv(metadata_path)
        
        # Process images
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
            return None, "Not enough test images"
        
        # Extract features
        X = []
        for img in images:
            features = extract_features(img)
            if features is not None:
                X.append(features[0])
        
        if len(X) < 2:
            return None, "Could not extract features from test images"
        
        X = np.array(X)
        
        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_true = le.fit_transform(labels[:len(X)])
        
        # Make predictions
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)
        
        # Calculate metrics
        metrics = {
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'mcc': matthews_corrcoef(y_true, y_pred),
            'kappa': cohen_kappa_score(y_true, y_pred),
            'accuracy': np.mean(y_true == y_pred)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'metrics': metrics,
            'confusion_matrix': cm,
            'class_names': le.classes_,
            'sample_count': len(X)
        }, "Success"
        
    except Exception as e:
        return None, f"Metrics calculation failed: {str(e)}"

def create_demo_image():
    """Create demo image"""
    try:
        img = np.full((128, 128, 3), [240, 200, 180], dtype=np.uint8)
        cv2.circle(img, (64, 64), 20, (139, 69, 19), -1)
        noise = np.random.normal(0, 3, (128, 128, 3))
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(img)
    except:
        return Image.fromarray(np.full((128, 128, 3), [200, 150, 100], dtype=np.uint8))

# Main app
def main():
    # Title
    st.title("🏥 Skin Cancer Detection Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Model status
    if model_info['loaded']:
        st.sidebar.success("✅ Model Loaded")
        st.sidebar.info(f"Classes: {len(class_names)}")
    else:
        st.sidebar.error("❌ Model Not Loaded")
        st.sidebar.warning("Run: python train_simple.py")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🖼️ Image Prediction", "📊 Model Metrics", "ℹ️ About"])
    
    with tab1:
        st.header("🖼️ Image Classification")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Upload Image")
            
            # File uploader
            uploaded_file = st.file_uploader(
                "Choose a skin lesion image...",
                type=['jpg', 'jpeg', 'png', 'bmp']
            )
            
            # Demo image button
            if st.button("📷 Use Demo Image"):
                demo_img = create_demo_image()
                st.session_state.demo_image = demo_img
                st.success("Demo image loaded!")
            
            # Display image
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                st.session_state.current_image = image
            elif 'demo_image' in st.session_state:
                st.image(st.session_state.demo_image, caption="Demo Image", use_column_width=True)
                st.session_state.current_image = st.session_state.demo_image
            else:
                st.info("Upload an image or use the demo image")
            
            # Predict button
            if st.button("🔍 Analyze Image", type="primary"):
                if 'current_image' in st.session_state:
                    with st.spinner("Analyzing image..."):
                        results, message = predict_image(st.session_state.current_image)
                        
                        if results:
                            st.session_state.prediction_results = results
                            st.success("✅ Analysis completed!")
                        else:
                            st.error(f"❌ Analysis failed: {message}")
                else:
                    st.warning("⚠️ Please upload an image first")
        
        with col2:
            st.subheader("📊 Results")
            
            if 'prediction_results' in st.session_state:
                results = st.session_state.prediction_results
                
                # Main prediction
                st.markdown(f"""
                <div style="background: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #1f77b4;">
                    <h3>🎯 Predicted Class</h3>
                    <h2>{results['predicted_class']}</h2>
                    <p><strong>Confidence:</strong> {results['confidence']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Probabilities
                st.subheader("📋 Class Probabilities")
                prob_df = pd.DataFrame(
                    list(results['probabilities'].items()), 
                    columns=['Class', 'Probability']
                )
                st.bar_chart(prob_df.set_index('Class'))
                
                # Detailed table
                st.dataframe(prob_df, use_container_width=True)
            else:
                st.info("👈 Upload an image and click 'Analyze Image' to see results")
    
    with tab2:
        st.header("📊 Model Performance Metrics")
        
        if st.button("🔄 Calculate Metrics", type="primary"):
            with st.spinner("Calculating metrics..."):
                metrics_data, message = calculate_metrics()
                
                if metrics_data:
                    st.session_state.metrics_data = metrics_data
                    st.success("✅ Metrics calculated successfully!")
                else:
                    st.error(f"❌ Metrics calculation failed: {message}")
        
        if 'metrics_data' in st.session_state:
            metrics_data = st.session_state.metrics_data
            metrics = metrics_data['metrics']
            
            # Metrics overview
            st.subheader("🎯 Overall Performance")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Precision", f"{metrics['precision']:.3f}")
                st.metric("Recall", f"{metrics['recall']:.3f}")
                st.metric("F1-Score", f"{metrics['f1_score']:.3f}")
            
            with col2:
                st.metric("Balanced Accuracy", f"{metrics['balanced_accuracy']:.3f}")
                st.metric("MCC", f"{metrics['mcc']:.3f}")
                st.metric("Kappa", f"{metrics['kappa']:.3f}")
            
            with col3:
                st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                st.metric("Sample Count", metrics_data['sample_count'])
                st.metric("Classes", len(metrics_data['class_names']))
            
            # Metrics table
            st.subheader("📈 Detailed Metrics")
            metrics_df = pd.DataFrame([
                ['Precision', metrics['precision']],
                ['Recall', metrics['recall']],
                ['F1-Score', metrics['f1_score']],
                ['Balanced Accuracy', metrics['balanced_accuracy']],
                ['Matthews Correlation', metrics['mcc']],
                ["Cohen's Kappa", metrics['kappa']],
                ['Accuracy', metrics['accuracy']]
            ], columns=['Metric', 'Value'])
            
            st.dataframe(metrics_df, use_container_width=True)
            
            # Confusion Matrix
            st.subheader("🔍 Confusion Matrix")
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                metrics_data['confusion_matrix'], 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=metrics_data['class_names'],
                yticklabels=metrics_data['class_names'],
                ax=ax
            )
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            plt.tight_layout()
            st.pyplot(fig)
            
        else:
            st.info("👈 Click 'Calculate Metrics' to see model performance")
    
    with tab3:
        st.header("ℹ️ About")
        
        st.markdown("""
        ## 🏥 Skin Cancer Detection System
        
        This dashboard provides AI-powered skin cancer detection with comprehensive metrics.
        
        ### 🎯 Features
        - **Image Classification**: 7 lesion types
        - **Comprehensive Metrics**: 6 performance metrics
        - **Visual Analytics**: Charts and visualizations
        - **Real-time Analysis**: Instant predictions
        
        ### 📊 Metrics Included
        - **Precision**: Proportion of correct positive predictions
        - **Recall**: Proportion of actual positives correctly identified  
        - **F1-Score**: Harmonic mean of precision and recall
        - **Balanced Accuracy**: Average recall across all classes
        - **Matthews Correlation**: Correlation between predictions and actual
        - **Cohen's Kappa**: Agreement between predictions and actual
        
        ### 🚀 Getting Started
        1. Go to **Image Prediction** tab
        2. Upload image or use demo
        3. Click **Analyze Image**
        4. Visit **Model Metrics** for performance data
        
        ### ⚠️ Disclaimer
        This system is for educational purposes only. 
        Always consult a qualified dermatologist for medical diagnosis.
        """)

if __name__ == "__main__":
    main()
