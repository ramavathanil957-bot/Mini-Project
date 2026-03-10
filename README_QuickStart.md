# 🚀 Quick Start Guide - Lightweight Skin Cancer Detection

## ⚡ Fast Setup (5 minutes)

For quick testing without downloading large datasets, use our lightweight version:

### Method 1: One-Command Setup
```bash
python quick_start.py
```

### Method 2: Step-by-Step

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Train Lightweight Model
```bash
python train_lightweight.py
```

#### 3. Launch Web Interface
```bash
python app.py
```

## 🎯 What This Does

- **Creates synthetic dataset** (70 images, 10 per lesion type)
- **Uses EfficientNet only** (faster than multiple CNNs)
- **Smaller images** (128x128 instead of 224x224)
- **Minimal PSO** (5 particles, 10 iterations)
- **Single classifier** (Random Forest)
- **Training time**: ~2-3 minutes
- **Memory usage**: ~1-2 GB

## 📊 Lightweight vs Full Dataset

| Feature | Lightweight | Full Dataset |
|---------|-------------|--------------|
| **Images** | 70 synthetic | 10,015 real |
| **Size** | 128x128 | 224x224 |
| **CNN Models** | 1 (EfficientNet) | 2 (Xception + EfficientNet) |
| **PSO Particles** | 5 | 20-30 |
| **PSO Iterations** | 10 | 50-100 |
| **Training Time** | 2-3 minutes | 2-4 hours |
| **Memory** | 1-2 GB | 4-8 GB |
| **Accuracy** | ~60-70% | ~85-90% |

## 🔧 Lightweight Configuration

```python
lightweight_config = {
    'image_size': (128, 128),           # Smaller images
    'cnn_models': ['efficientnet'],     # Single CNN model
    'pso_particles': 5,                 # Minimal PSO
    'pso_iterations': 10,               # Few iterations
    'use_ensemble': False,              # Single classifier
    'use_adaptive_pso': False           # Standard PSO
}
```

## 🎨 Synthetic Dataset Features

The lightweight version creates synthetic skin lesion images with:

- **7 lesion types** with distinct visual patterns
- **Realistic textures** and colors for each type
- **Variations** in size, position, and appearance
- **Noise and artifacts** for realistic training

### Lesion Patterns Generated:
- **Melanocytic Nevus**: Brown circular lesions
- **Melanoma**: Irregular dark patches
- **Basal Cell Carcinoma**: Pearly lesions with ulceration
- **Benign Keratosis**: Scaly, multiple patches
- **Actinic Keratosis**: Rough surface textures
- **Dermatofibroma**: Firm papules
- **Vascular Lesion**: Red/purple lesions

## 🖥️ Web Interface Features

Even with lightweight model, you get:

- **Image upload** and prediction
- **Confidence scores**
- **Class probabilities**
- **Responsive design**
- **Demo explanations** (placeholder XAI)

## 📈 Expected Performance

With lightweight setup:
- **Training accuracy**: 60-70%
- **Inference time**: <1 second
- **Memory usage**: <2 GB
- **Disk space**: ~100 MB

## 🔄 From Lightweight to Full

When ready for production:

1. **Download HAM10000 dataset**:
   ```bash
   python train_model.py --download_instructions
   ```

2. **Train full model**:
   ```bash
   python train_model.py --data_dir path/to/images --metadata_path path/to/metadata.csv
   ```

3. **Keep same web interface** - just with better accuracy!

## 🛠️ Troubleshooting

### Common Issues:

**Memory Error:**
```bash
# Reduce PSO particles further
python train_lightweight.py  # Uses minimal settings
```

**Import Error:**
```bash
# Install dependencies
pip install -r requirements.txt
```

**Training Too Slow:**
```bash
# Use even smaller config in train_lightweight.py
'pso_particles': 3,
'pso_iterations': 5
```

## 🎯 Use Cases

### Lightweight Version Good For:
- **Learning the pipeline**
- **Testing code changes**
- **Demo purposes**
- **Development environment**
- **Limited resources**

### Full Version Needed For:
- **Medical research**
- **Production deployment**
- **High accuracy requirements**
- **Real medical diagnosis**
- **Publication quality results**

## 📞 Support

For issues:
1. Check the error messages in console
2. Ensure all dependencies are installed
3. Verify Python version (3.8+)
4. Try running with synthetic data first

## 🏁 Next Steps

After successful lightweight setup:

1. **Explore the code** in `src/` directory
2. **Modify configurations** in training scripts
3. **Add new CNN models** to `cnn_features.py`
4. **Experiment with PSO parameters**
5. **Download full dataset** for production use

---

**⚠️ Important**: The lightweight version uses synthetic data and is for **development/testing only**. For medical applications, always use the full HAM10000 dataset and consult medical professionals.
