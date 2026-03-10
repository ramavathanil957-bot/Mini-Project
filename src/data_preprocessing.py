import cv2
import numpy as np
from PIL import Image
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

class DataPreprocessor:
    def __init__(self, image_size=(224, 224)):
        self.image_size = image_size
        self.label_encoder = LabelEncoder()
        
    def load_image(self, image_path):
        """Load and preprocess a single image"""
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, self.image_size)
            
            # Normalize pixel values to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            return img
            
        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            return None
    
    def preprocess_dataset(self, image_paths, labels):
        """Preprocess entire dataset"""
        images = []
        valid_labels = []
        
        print("Preprocessing dataset...")
        for i, (img_path, label) in enumerate(zip(image_paths, labels)):
            img = self.load_image(img_path)
            if img is not None:
                images.append(img)
                valid_labels.append(label)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(image_paths)} images")
        
        images = np.array(images)
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(valid_labels)
        labels_categorical = to_categorical(labels_encoded)
        
        print(f"Successfully processed {len(images)} images")
        print(f"Number of classes: {len(self.label_encoder.classes_)}")
        
        return images, labels_categorical, self.label_encoder.classes_
    
    def augment_image(self, image):
        """Apply data augmentation to a single image"""
        # Random rotation
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h))
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
        
        # Random brightness adjustment
        if np.random.random() > 0.5:
            brightness_factor = np.random.uniform(0.8, 1.2)
            image = np.clip(image * brightness_factor, 0, 1)
        
        return image
    
    def create_augmented_dataset(self, images, labels, augment_factor=2):
        """Create augmented dataset"""
        augmented_images = []
        augmented_labels = []
        
        for img, label in zip(images, labels):
            # Add original image
            augmented_images.append(img)
            augmented_labels.append(label)
            
            # Add augmented versions
            for _ in range(augment_factor - 1):
                aug_img = self.augment_image(img)
                augmented_images.append(aug_img)
                augmented_labels.append(label)
        
        return np.array(augmented_images), np.array(augmented_labels)
    
    def visualize_samples(self, images, labels, class_names, num_samples=5):
        """Visualize sample images with their labels"""
        plt.figure(figsize=(15, 10))
        
        for i in range(min(num_samples, len(images))):
            plt.subplot(1, num_samples, i + 1)
            plt.imshow(images[i])
            plt.title(f"Class: {class_names[np.argmax(labels[i])]}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.show()

def load_ham10000_metadata(metadata_path):
    """Load HAM10000 dataset metadata"""
    import pandas as pd
    
    df = pd.read_csv(metadata_path)
    
    # Map lesion types to descriptive names
    lesion_type_dict = {
        'nv': 'Melanocytic Nevus',
        'mel': 'Melanoma',
        'bkl': 'Benign Keratosis',
        'bcc': 'Basal Cell Carcinoma',
        'akiec': 'Actinic Keratosis',
        'vasc': 'Vascular Lesion',
        'df': 'Dermatofibroma'
    }
    
    df['cell_type'] = df['dx'].map(lesion_type_dict)
    
    return df

def prepare_image_paths_and_labels(data_dir, metadata_df):
    """Prepare image paths and labels from metadata"""
    image_paths = []
    labels = []
    
    for idx, row in metadata_df.iterrows():
        # Try both possible image formats
        img_path_part1 = os.path.join(data_dir, f"{row['image_id']}.jpg")
        img_path_part2 = os.path.join(data_dir, 'HAM10000_images_part_2', f"{row['image_id']}.jpg")
        
        if os.path.exists(img_path_part1):
            image_paths.append(img_path_part1)
            labels.append(row['cell_type'])
        elif os.path.exists(img_path_part2):
            image_paths.append(img_path_part2)
            labels.append(row['cell_type'])
    
    return image_paths, labels
