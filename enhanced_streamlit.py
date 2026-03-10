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
    confusion_matrix, classification_report, accuracy_score
)
import os

# Configure page
st.set_page_config(
    page_title="Skin Cancer Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .prediction-card {
        background: #f8f9fa;
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #28a745;
        margin: 20px 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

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

def calculate_all_metrics():
    """Calculate all model metrics on the full dataset"""
    try:
        if model is None:
            return None, "Model not loaded"
        
        # Load test data
        metadata_path = "data/simple_dataset/metadata.csv"
        if not os.path.exists(metadata_path):
            return None, "Test data not found"
        
        metadata_df = pd.read_csv(metadata_path)
        
        # Process ALL images
        images = []
        labels = []
        
        for _, row in metadata_df.iterrows():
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
        valid_labels = []
        
        for i, img in enumerate(images):
            features = extract_features(img)
            if features is not None:
                X.append(features[0])
                valid_labels.append(labels[i])
        
        if len(X) < 2:
            return None, "Could not extract features from test images"
        
        X = np.array(X)
        
        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_true = le.fit_transform(valid_labels)
        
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
            'accuracy': accuracy_score(y_true, y_pred)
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
        
        # Classification report
        class_report = classification_report(y_true, y_pred, target_names=le.classes_, output_dict=True)
        
        return {
            'metrics': metrics,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm,
            'class_names': le.classes_,
            'sample_count': len(X),
            'class_report': class_report,
            'predictions': y_pred,
            'true_labels': y_true,
            'probabilities': y_prob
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

def get_confidence_color(confidence):
    """Get color based on confidence level"""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"

def display_overall_metrics(metrics_data):
    """Display overall metrics with percentage"""
    metrics = metrics_data['metrics']
    
    # Overall accuracy as percentage
    accuracy_percent = metrics['accuracy'] * 100
    
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Overall Model Accuracy</div>
        <div class="metric-value">{accuracy_percent:.1f}%</div>
        <div class="metric-label">Based on {metrics_data['sample_count']} test samples</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Other metrics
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
        st.metric("Samples", metrics_data['sample_count'])
        st.metric("Classes", len(metrics_data['class_names']))
        st.metric("Features", feature_shape)

def display_all_matrices(metrics_data):
    """Display all matrices and detailed metrics"""
    
    # Confusion Matrix
    st.subheader("🔍 Confusion Matrix")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        metrics_data['confusion_matrix'], 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=metrics_data['class_names'],
        yticklabels=metrics_data['class_names'],
        ax=ax
    )
    ax.set_title('Confusion Matrix - Actual vs Predicted')
    ax.set_xlabel('Predicted Class')
    ax.set_ylabel('Actual Class')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Per-Class Performance Matrix
    st.subheader("📊 Per-Class Performance Matrix")
    per_class_data = []
    for class_name, class_metrics in metrics_data['per_class_metrics'].items():
        per_class_data.append([
            class_name,
            f"{class_metrics['precision']:.3f}",
            f"{class_metrics['recall']:.3f}",
            f"{class_metrics['f1_score']:.3f}",
            f"{class_metrics['precision']*100:.1f}%",
            f"{class_metrics['recall']*100:.1f}%",
            f"{class_metrics['f1_score']*100:.1f}%"
        ])
    
    per_class_df = pd.DataFrame(per_class_data, 
        columns=['Class', 'Precision', 'Recall', 'F1-Score', 'Precision %', 'Recall %', 'F1-Score %'])
    st.dataframe(per_class_df, use_container_width=True)
    
    # Detailed Metrics Table
    st.subheader("📈 Detailed Performance Metrics")
    metrics_df = pd.DataFrame([
        ['Precision', f"{metrics_data['metrics']['precision']:.4f}", f"{metrics_data['metrics']['precision']*100:.2f}%", "Weighted average of precision across all classes"],
        ['Recall', f"{metrics_data['metrics']['recall']:.4f}", f"{metrics_data['metrics']['recall']*100:.2f}%", "Weighted average of recall across all classes"],
        ['F1-Score', f"{metrics_data['metrics']['f1_score']:.4f}", f"{metrics_data['metrics']['f1_score']*100:.2f}%", "Weighted average of F1-score across all classes"],
        ['Balanced Accuracy', f"{metrics_data['metrics']['balanced_accuracy']:.4f}", f"{metrics_data['metrics']['balanced_accuracy']*100:.2f}%", "Average recall across all classes"],
        ['Matthews Correlation', f"{metrics_data['metrics']['mcc']:.4f}", f"{(metrics_data['metrics']['mcc']+1)*50:.1f}%", "Correlation between predicted and actual classifications"],
        ["Cohen's Kappa", f"{metrics_data['metrics']['kappa']:.4f}", f"{metrics_data['metrics']['kappa']*100:.2f}%", "Agreement between predicted and actual classifications"],
        ['Accuracy', f"{metrics_data['metrics']['accuracy']:.4f}", f"{metrics_data['metrics']['accuracy']*100:.2f}%", "Overall classification accuracy"]
    ], columns=['Metric', 'Value', 'Percentage', 'Description'])
    
    st.dataframe(metrics_df, use_container_width=True)
    
    # Classification Report
    st.subheader("📋 Full Classification Report")
    report_text = classification_report(
        metrics_data['true_labels'], 
        metrics_data['predictions'],
        target_names=metrics_data['class_names']
    )
    st.text(report_text)

# Auto-calculate metrics on startup
@st.cache_data
def get_startup_metrics():
    """Calculate metrics on startup"""
    return calculate_all_metrics()

# Main app
def main():
    # Title
    st.title("🏥 Enhanced Skin Cancer Detection Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Model status
    if model_info['loaded']:
        st.sidebar.success("✅ Model Loaded Successfully")
        st.sidebar.info(f"Classes: {len(class_names)}")
        
        # Auto-calculate metrics
        if 'metrics_data' not in st.session_state:
            with st.sidebar:
                with st.spinner("Calculating comprehensive metrics..."):
                    metrics_data, message = get_startup_metrics()
                    if metrics_data:
                        st.session_state.metrics_data = metrics_data
                        st.success("✅ All metrics calculated!")
                    else:
                        st.error(f"❌ {message}")
    else:
        st.sidebar.error("❌ Model Not Loaded")
        st.sidebar.warning("Run: python train_simple.py")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🖼️ Image Analysis", "📊 Complete Metrics", "ℹ️ About"])
    
    with tab1:
        st.header("🖼️ Image Analysis with Complete Metrics")
        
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
            
            # Analyze button
            if st.button("🔍 Analyze Image", type="primary"):
                if 'current_image' in st.session_state:
                    with st.spinner("Analyzing image and calculating metrics..."):
                        results, message = predict_image(st.session_state.current_image)
                        
                        if results:
                            st.session_state.prediction_results = results
                            st.success("✅ Image analysis completed!")
                        else:
                            st.error(f"❌ Analysis failed: {message}")
                else:
                    st.warning("⚠️ Please upload an image first")
        
        with col2:
            st.subheader("📊 Analysis Results")
            
            if 'prediction_results' in st.session_state:
                results = st.session_state.prediction_results
                
                # Prediction card with confidence styling
                confidence_class = get_confidence_color(results['confidence'])
                
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>🎯 Predicted Class</h3>
                    <h2>{results['predicted_class']}</h2>
                    <p><strong>Confidence:</strong> <span class="{confidence_class}">{results['confidence']:.3f} ({results['confidence']*100:.1f}%)</span></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Probabilities
                st.subheader("📋 Class Probabilities")
                prob_df = pd.DataFrame(
                    list(results['probabilities'].items()), 
                    columns=['Class', 'Probability']
                )
                prob_df['Percentage'] = (prob_df['Probability'] * 100).round(2)
                prob_df = prob_df.sort_values('Probability', ascending=False)
                
                # Create color-coded bar chart
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['#28a745' if prob >= 0.5 else '#ffc107' if prob >= 0.3 else '#dc3545' for prob in prob_df['Probability']]
                bars = ax.bar(prob_df['Class'], prob_df['Probability'], color=colors)
                ax.set_title('Class Probability Distribution')
                ax.set_xlabel('Class')
                ax.set_ylabel('Probability')
                ax.set_ylim(0, 1)
                plt.xticks(rotation=45)
                
                # Add percentage labels on bars
                for bar, prob in zip(bars, prob_df['Probability']):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{prob*100:.1f}%', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Detailed probabilities table
                st.dataframe(prob_df, use_container_width=True)
                
            else:
                st.info("👈 Upload an image and click 'Analyze Image' to see complete results")
    
    with tab2:
        st.header("📊 Complete Model Metrics Dashboard")
        
        # Show metrics if available
        if 'metrics_data' in st.session_state:
            metrics_data = st.session_state.metrics_data
            
            # Overall metrics with percentage
            display_overall_metrics(metrics_data)
            
            # All matrices
            display_all_matrices(metrics_data)
            
        else:
            st.warning("⚠️ Metrics not calculated yet. Please wait for auto-calculation or check model status.")
            
            # Manual calculation button
            if st.button("🔄 Recalculate All Metrics", type="primary"):
                with st.spinner("Calculating comprehensive metrics..."):
                    metrics_data, message = calculate_all_metrics()
                    
                    if metrics_data:
                        st.session_state.metrics_data = metrics_data
                        st.success("✅ All metrics calculated successfully!")
                        st.rerun()
                    else:
                        st.error(f"❌ Metrics calculation failed: {message}")
    
    with tab3:
        st.header("ℹ️ About")
        
        st.markdown("""
        ## 🏥 Enhanced Skin Cancer Detection System
        
        This dashboard provides comprehensive AI-powered skin cancer detection with complete metrics visualization.
        
        ### 🎯 Enhanced Features
        - **Image Analysis**: Upload and analyze skin lesion images
        - **Complete Metrics**: All 6 performance metrics with percentages
        - **Visual Matrices**: Confusion matrix and performance matrices
        - **Real-time Analysis**: Instant predictions with confidence scores
        - **Percentage Display**: All metrics shown as percentages
        
        ### 📊 Complete Metrics Included
        - **Precision**: Weighted precision with percentage
        - **Recall**: Weighted recall with percentage  
        - **F1-Score**: Weighted F1-score with percentage
        - **Balanced Accuracy**: Average recall with percentage
        - **Matthews Correlation**: Correlation with percentage
        - **Cohen's Kappa**: Agreement with percentage
        - **Overall Accuracy**: Main accuracy percentage
        
        ### 🎨 Visual Features
        - **Color-coded Confidence**: Green (high), Yellow (medium), Red (low)
        - **Interactive Charts**: Probability distributions
        - **Heatmaps**: Confusion matrix visualization
        - **Performance Tables**: Detailed breakdown
        
        ### 🚀 How to Use
        1. Go to **Image Analysis** tab
        2. Upload image or use demo
        3. Click **Analyze Image** for complete results
        4. View **Complete Metrics** for all performance data
        
        ### ⚠️ Disclaimer
        This system is for educational purposes only. 
        Always consult a qualified dermatologist for medical diagnosis.
        """)

if __name__ == "__main__":
    main()
