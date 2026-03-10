import streamlit as st
import joblib
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix, classification_report
)
import traceback
import os
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Skin Cancer Detection Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-message {
        background: #d4edda;
        padding: 1rem;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .error-message {
        background: #f8d7da;
        padding: 1rem;
        border-radius: 5px;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# Global variables
@st.cache_resource
def load_model():
    """Load model with caching"""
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

# Load model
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
        
        # Create results dictionary
        results = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
        }
        
        return results, "Success"
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, f"Prediction failed: {str(e)}"

def calculate_comprehensive_metrics():
    """Calculate all model metrics"""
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
        max_samples = 20  # Limit for speed
        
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
        
        # Calculate all metrics
        metrics = {
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'mcc': matthews_corrcoef(y_true, y_pred),
            'kappa': cohen_kappa_score(y_true, y_pred),
            'accuracy': np.mean(y_true == y_pred)
        }
        
        # Per-class metrics
        per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        per_class_metrics = {}
        for i, class_name in enumerate(le.classes_):
            if i < len(per_class_precision):
                per_class_metrics[class_name] = {
                    'precision': float(per_class_precision[i]),
                    'recall': float(per_class_recall[i]),
                    'f1_score': float(per_class_f1[i])
                }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'overall_metrics': metrics,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm,
            'class_names': le.classes_,
            'sample_count': len(X)
        }, "Success"
        
    except Exception as e:
        st.error(f"Metrics calculation error: {e}")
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

def create_metrics_chart(metrics_data):
    """Create comprehensive metrics chart"""
    if not metrics_data:
        return None
    
    metrics = metrics_data['overall_metrics']
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=('Precision', 'Recall', 'F1-Score', 'Balanced Accuracy', 'MCC', 'Kappa'),
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
                [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]]
    )
    
    # Add indicators
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['precision'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Precision"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "darkblue"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 0.8], 'color': "gray"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.9}}),
        delta={'reference': 0.8},
        number={'valueformat': ".3f"}
    ), row=1, col=1)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['recall'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Recall"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "darkgreen"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 0.8], 'color': "gray"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.9}}),
        delta={'reference': 0.8},
        number={'valueformat': ".3f"}
    ), row=1, col=2)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['f1_score'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "F1-Score"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "darkorange"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 0.8], 'color': "gray"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.9}}),
        delta={'reference': 0.8},
        number={'valueformat': ".3f"}
    ), row=1, col=3)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['balanced_accuracy'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Balanced Accuracy"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "purple"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 0.8], 'color': "gray"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.9}}),
        delta={'reference': 0.8},
        number={'valueformat': ".3f"}
    ), row=2, col=1)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['mcc'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "MCC"},
        gauge={'axis': {'range': [-1, 1]},
               'bar': {'color': "darkred"},
               'steps': [{'range': [-1, 0], 'color': "lightcoral"},
                         {'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 1], 'color': "lightgreen"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.7}}),
        delta={'reference': 0.7},
        number={'valueformat': ".3f"}
    ), row=2, col=2)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=metrics['kappa'],
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Cohen's Kappa"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "teal"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 0.8], 'color': "gray"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                            'thickness': 0.75, 'value': 0.8}}),
        delta={'reference': 0.8},
        number={'valueformat': ".3f"}
    ), row=2, col=3)
    
    fig.update_layout(
        height=600,
        title_text="Comprehensive Model Performance Metrics"
    )
    
    return fig

def create_confusion_matrix_chart(cm, class_names):
    """Create confusion matrix heatmap"""
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=class_names,
        y=class_names,
        color_continuous_scale='Blues',
        text_auto=True,
        aspect="auto"
    )
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class"
    )
    
    return fig

def create_probability_chart(probabilities):
    """Create probability distribution chart"""
    classes = list(probabilities.keys())
    probs = list(probabilities.values())
    
    fig = px.bar(
        x=classes,
        y=probs,
        title="Class Probability Distribution",
        labels={'x': 'Class', 'y': 'Probability'},
        color=probs,
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(
        xaxis_tickangle=-45,
        yaxis_range=[0, 1]
    )
    
    return fig

def create_per_class_metrics_chart(per_class_metrics):
    """Create per-class metrics comparison chart"""
    if not per_class_metrics:
        return None
    
    classes = list(per_class_metrics.keys())
    precision = [per_class_metrics[cls]['precision'] for cls in classes]
    recall = [per_class_metrics[cls]['recall'] for cls in classes]
    f1 = [per_class_metrics[cls]['f1_score'] for cls in classes]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(name='Precision', x=classes, y=precision, marker_color='blue'))
    fig.add_trace(go.Bar(name='Recall', x=classes, y=recall, marker_color='green'))
    fig.add_trace(go.Bar(name='F1-Score', x=classes, y=f1, marker_color='orange'))
    
    fig.update_layout(
        title='Per-Class Performance Metrics',
        xaxis_title='Class',
        yaxis_title='Score',
        barmode='group',
        xaxis_tickangle=-45,
        yaxis_range=[0, 1]
    )
    
    return fig

# Main dashboard
def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Skin Cancer Detection Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Model status
    if model_info['loaded']:
        st.sidebar.success("✅ Model Loaded Successfully")
        st.sidebar.info(f"Classes: {len(class_names)}")
    else:
        st.sidebar.error("❌ Model Not Loaded")
        st.sidebar.warning("Please run: python train_simple.py")
    
    # Navigation
    page = st.sidebar.selectbox(
        "📍 Navigate to:",
        ["🖼️ Image Prediction", "📊 Model Metrics", "📈 Analytics", "ℹ️ About"]
    )
    
    if page == "🖼️ Image Prediction":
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
            st.subheader("📊 Prediction Results")
            
            if 'prediction_results' in st.session_state:
                results = st.session_state.prediction_results
                
                # Main prediction
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🎯 Predicted Class</h3>
                    <h2>{results['predicted_class']}</h2>
                    <p>Confidence: {results['confidence']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability chart
                prob_chart = create_probability_chart(results['probabilities'])
                st.plotly_chart(prob_chart, use_container_width=True)
                
                # Detailed probabilities
                st.subheader("📋 Detailed Probabilities")
                prob_df = pd.DataFrame(list(results['probabilities'].items()), 
                                     columns=['Class', 'Probability'])
                st.dataframe(prob_df, use_container_width=True)
            else:
                st.info("👈 Upload an image and click 'Analyze Image' to see results")
    
    elif page == "📊 Model Metrics":
        st.header("📊 Model Performance Metrics")
        
        if st.button("🔄 Calculate Metrics", type="primary"):
            with st.spinner("Calculating comprehensive metrics..."):
                metrics_data, message = calculate_comprehensive_metrics()
                
                if metrics_data:
                    st.session_state.metrics_data = metrics_data
                    st.success("✅ Metrics calculated successfully!")
                else:
                    st.error(f"❌ Metrics calculation failed: {message}")
        
        if 'metrics_data' in st.session_state:
            metrics_data = st.session_state.metrics_data
            
            # Overall metrics
            st.subheader("🎯 Overall Performance")
            metrics_chart = create_metrics_chart(metrics_data)
            st.plotly_chart(metrics_chart, use_container_width=True)
            
            # Metrics table
            overall_metrics = metrics_data['overall_metrics']
            metrics_df = pd.DataFrame([
                ['Accuracy', overall_metrics['accuracy']],
                ['Precision', overall_metrics['precision']],
                ['Recall', overall_metrics['recall']],
                ['F1-Score', overall_metrics['f1_score']],
                ['Balanced Accuracy', overall_metrics['balanced_accuracy']],
                ['Matthews Correlation', overall_metrics['mcc']],
                ["Cohen's Kappa", overall_metrics['kappa']]
            ], columns=['Metric', 'Value'])
            
            st.dataframe(metrics_df, use_container_width=True)
            
            # Confusion Matrix
            st.subheader("🔍 Confusion Matrix")
            cm_chart = create_confusion_matrix_chart(
                metrics_data['confusion_matrix'], 
                metrics_data['class_names']
            )
            st.plotly_chart(cm_chart, use_container_width=True)
            
            # Per-class metrics
            st.subheader("📈 Per-Class Performance")
            per_class_chart = create_per_class_metrics_chart(metrics_data['per_class_metrics'])
            st.plotly_chart(per_class_chart, use_container_width=True)
            
            # Sample info
            st.info(f"📊 Based on {metrics_data['sample_count']} test samples")
        else:
            st.info("👈 Click 'Calculate Metrics' to see model performance")
    
    elif page == "📈 Analytics":
        st.header("📈 Analytics & Insights")
        
        # Feature importance (placeholder for now)
        st.subheader("🔍 Feature Analysis")
        
        feature_info = pd.DataFrame([
            ['Color Statistics', 12, 'Mean, std, min, max for RGB channels'],
            ['Texture Features', 4, 'Mean, std, 25th, 75th percentiles'],
            ['Shape Features', 2, 'Area and circularity of lesions'],
            ['Histogram Features', 16, 'Color distribution histogram']
        ], columns=['Feature Type', 'Count', 'Description'])
        
        st.dataframe(feature_info, use_container_width=True)
        
        # Model information
        st.subheader("🤖 Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h4>Model Details</h4>
                <p><strong>Type:</strong> Random Forest</p>
                <p><strong>Features:</strong> 34 dimensions</p>
                <p><strong>Classes:</strong> 7 lesion types</p>
                <p><strong>Training:</strong> Synthetic data</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h4>Lesion Types</h4>
                <ul>
                    <li>Melanocytic Nevus</li>
                    <li>Melanoma</li>
                    <li>Basal Cell Carcinoma</li>
                    <li>Benign Keratosis</li>
                    <li>Actinic Keratosis</li>
                    <li>Dermatofibroma</li>
                    <li>Vascular Lesion</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    elif page == "ℹ️ About":
        st.header("ℹ️ About This Dashboard")
        
        st.markdown("""
        ## 🏥 Skin Cancer Detection System
        
        This dashboard provides an AI-powered skin cancer detection system with comprehensive performance metrics.
        
        ### 🎯 Key Features
        
        - **Image Classification**: Classify skin lesions into 7 categories
        - **Comprehensive Metrics**: 6 different performance metrics
        - **Visual Analytics**: Interactive charts and visualizations
        - **Real-time Analysis**: Instant predictions with confidence scores
        
        ### 📊 Performance Metrics
        
        - **Precision**: Proportion of correct positive predictions
        - **Recall**: Proportion of actual positives correctly identified
        - **F1-Score**: Harmonic mean of precision and recall
        - **Balanced Accuracy**: Average recall across all classes
        - **Matthews Correlation**: Correlation between predicted and actual
        - **Cohen's Kappa**: Agreement between predicted and actual
        
        ### ⚠️ Disclaimer
        
        This system is for educational and research purposes only. 
        Always consult a qualified dermatologist for medical diagnosis.
        
        ### 🚀 Getting Started
        
        1. Go to **Image Prediction** page
        2. Upload a skin lesion image or use demo image
        3. Click **Analyze Image** for instant results
        4. Visit **Model Metrics** to see performance data
        """)

if __name__ == "__main__":
    main()
