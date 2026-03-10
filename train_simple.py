#!/usr/bin/env python3
"""
Simple training script using basic libraries only
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm

def create_simple_dataset():
    """Create a simple synthetic dataset"""
    print("Creating simple synthetic dataset...")
    
    # Create directory
    os.makedirs("data/simple_dataset", exist_ok=True)
    
    # Define lesion types and colors
    lesion_types = {
        'Melanocytic Nevus': (139, 69, 19),      # Brown
        'Melanoma': (50, 50, 50),                # Dark gray/black
        'Basal Cell Carcinoma': (245, 222, 179), # Pearly
        'Benign Keratosis': (210, 180, 140),     # Scaly brown
        'Actinic Keratosis': (255, 200, 150),    # Rough pink
        'Dermatofibroma': (160, 82, 45),         # Dark brown
        'Vascular Lesion': (178, 34, 34)         # Red
    }
    
    # Create metadata and images
    metadata = []
    image_count = 0
    
    for lesion_type, base_color in lesion_types.items():
        for i in range(10):  # 10 images per class
            image_id = f"img_{image_count:03d}"
            
            # Create synthetic image
            img = create_synthetic_image(base_color, lesion_type)
            
            # Save image
            img_path = f"data/simple_dataset/{image_id}.jpg"
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            
            # Add to metadata
            metadata.append({
                'image_id': image_id,
                'lesion_type': lesion_type,
                'age': np.random.randint(20, 80),
                'sex': np.random.choice(['male', 'female'])
            })
            
            image_count += 1
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv("data/simple_dataset/metadata.csv", index=False)
    
    print(f"Created {len(metadata)} synthetic images")
    return "data/simple_dataset", "data/simple_dataset/metadata.csv"

def create_synthetic_image(base_color, lesion_type):
    """Create a synthetic lesion image"""
    # Base skin color
    img = np.full((128, 128, 3), [240, 200, 180], dtype=np.uint8)
    
    # Add noise for texture
    noise = np.random.normal(0, 10, (128, 128, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Create lesion based on type
    center_x, center_y = np.random.randint(30, 98, 2)
    
    if lesion_type == 'Melanocytic Nevus':
        # Circular mole
        radius = np.random.randint(10, 25)
        cv2.circle(img, (center_x, center_y), radius, base_color, -1)
        
    elif lesion_type == 'Melanoma':
        # Irregular shape
        points = []
        num_points = np.random.randint(6, 12)
        for _ in range(num_points):
            angle = np.random.uniform(0, 2*np.pi)
            r = np.random.uniform(15, 35)
            x = int(center_x + r * np.cos(angle))
            y = int(center_y + r * np.sin(angle))
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(img, [points], base_color)
        
    elif lesion_type == 'Basal Cell Carcinoma':
        # Pearly with center
        radius = np.random.randint(12, 20)
        cv2.circle(img, (center_x, center_y), radius, base_color, -1)
        # Add ulceration
        cv2.circle(img, (center_x, center_y), radius//3, (100, 80, 60), -1)
        
    elif lesion_type == 'Benign Keratosis':
        # Multiple small patches
        for _ in range(np.random.randint(3, 7)):
            x, y = np.random.randint(20, 108, 2)
            r = np.random.randint(5, 12)
            cv2.circle(img, (x, y), r, base_color, -1)
            
    elif lesion_type == 'Actinic Keratosis':
        # Rough texture
        for _ in range(20):
            x, y = np.random.randint(20, 108, 2)
            cv2.circle(img, (x, y), 2, base_color, -1)
            
    elif lesion_type == 'Dermatofibroma':
        # Firm papule
        radius = np.random.randint(8, 15)
        cv2.circle(img, (center_x, center_y), radius, base_color, -1)
        
    elif lesion_type == 'Vascular Lesion':
        # Red vascular pattern
        radius = np.random.randint(10, 20)
        cv2.circle(img, (center_x, center_y), radius, base_color, -1)
        # Add vessels
        for angle in [0, 90, 180, 270]:
            rad = angle * np.pi / 180
            x2 = int(center_x + radius * np.cos(rad))
            y2 = int(center_y + radius * np.sin(rad))
            cv2.line(img, (center_x, center_y), (x2, y2), base_color, 1)
    
    return img

def extract_simple_features(images):
    """Extract simple features from images"""
    print("Extracting simple features...")
    
    features = []
    for img in tqdm(images):
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Extract basic features
        feature_vector = []
        
        # 1. Color statistics
        for channel in range(3):
            channel_data = img[:, :, channel]
            feature_vector.extend([
                np.mean(channel_data),
                np.std(channel_data),
                np.min(channel_data),
                np.max(channel_data)
            ])
        
        # 2. Texture features
        feature_vector.extend([
            np.mean(gray),
            np.std(gray),
            np.percentile(gray, 25),
            np.percentile(gray, 75)
        ])
        
        # 3. Shape features (simple)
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
        
        # 4. Histogram features
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        feature_vector.extend(hist.flatten())
        
        features.append(feature_vector)
    
    return np.array(features)

def train_simple_model():
    """Train a simple model"""
    print("=" * 60)
    print("SIMPLE SKIN CANCER DETECTION TRAINING")
    print("=" * 60)
    
    # Create dataset
    data_dir, metadata_path = create_simple_dataset()
    
    # Load data
    print("\nLoading data...")
    metadata_df = pd.read_csv(metadata_path)
    print(f"Loaded {len(metadata_df)} samples")
    
    # Load images
    images = []
    labels = []
    
    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df)):
        img_path = os.path.join(data_dir, f"{row['image_id']}.jpg")
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(row['lesion_type'])
    
    print(f"Loaded {len(images)} images")
    
    # Extract features
    X = extract_simple_features(images)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    class_names = label_encoder.classes_
    
    print(f"Feature shape: {X.shape}")
    print(f"Classes: {class_names}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Split: Train={len(X_train)}, Test={len(X_test)}")
    
    # Train Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Evaluate
    print("\nEvaluating model...")
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Save model
    import joblib
    os.makedirs("models", exist_ok=True)
    joblib.dump({
        'model': rf,
        'label_encoder': label_encoder,
        'class_names': class_names,
        'feature_shape': X.shape[1]
    }, "models/simple_model.pkl")
    
    print(f"Model saved to models/simple_model.pkl")
    
    # Test with a sample image
    print("\nTesting with sample image...")
    test_img = X_test[0:1]  # Take first test sample
    test_pred = rf.predict(test_img)[0]
    test_prob = rf.predict_proba(test_img)[0]
    
    print(f"Sample prediction: {class_names[test_pred]}")
    print("Probabilities:")
    for i, cls in enumerate(class_names):
        print(f"  {cls}: {test_prob[i]:.4f}")
    
    return accuracy, class_names

def create_simple_app():
    """Create a simple web app"""
    print("\nCreating simple web app...")
    
    app_code = '''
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
    title="🏥 Simple Skin Cancer Detection",
    description="Upload a skin lesion image for classification. This is a simplified model for demonstration."
)

if __name__ == "__main__":
    iface.launch()
'''
    
    with open("simple_app.py", "w") as f:
        f.write(app_code)
    
    print("Simple app created: simple_app.py")

def main():
    """Main function"""
    try:
        # Train model
        accuracy, class_names = train_simple_model()
        
        # Create simple app
        create_simple_app()
        
        print("\n" + "=" * 60)
        print("SIMPLE TRAINING COMPLETED!")
        print("=" * 60)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Classes: {list(class_names)}")
        print("\nNext steps:")
        print("1. Run simple app: python simple_app.py")
        print("2. Open http://localhost:7860")
        print("3. Upload images to test predictions")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
