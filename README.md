# 🏏 Cricket Ball Detection with YOLOv8

A complete pipeline for training a custom YOLOv8 model to detect cricket balls in images and videos. This project uses the comprehensive Cricket Ball Dataset from Kaggle, featuring 1,778 annotated images optimized for real-world cricket analysis applications.

## 📋 Table of Contents

- [Features](#features)
- [Dataset Information](#dataset-information)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Model Configuration](#model-configuration)
- [Training Parameters](#training-parameters)
- [Export Options](#export-options)
- [Project Structure](#project-structure)
- [Performance Tips](#performance-tips)
- [Applications](#applications)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **Complete Training Pipeline**: End-to-end solution from data preparation to model deployment
- **Multiple Model Sizes**: Choose from nano (fastest) to extra-large (most accurate) YOLOv8 models
- **Auto Device Detection**: Automatically uses GPU if available, falls back to CPU
- **Image & Video Inference**: Process single images or entire video streams
- **Model Export**: Export trained models to ONNX, TensorFlow Lite, CoreML, and more
- **Visualization**: Built-in matplotlib visualization for detection results
- **Comprehensive Metrics**: Track mAP, precision, recall during training and validation

## 📊 Dataset Information

**Source**: [Cricket Ball Dataset for YOLO on Kaggle](https://www.kaggle.com/datasets/kushagra3204/cricket-ball-dataset-for-yolo)

**Statistics**:
- Total Images: 1,778 annotated images
- Format: YOLOv8 compatible
- Classes: 1 (cricket_ball)
- Annotations: Bounding boxes in YOLO format

**Dataset Diversity**:
- ⚡ **In-Action Balls**: Deliveries, fielding plays, various gameplay scenarios
- 🌤️ **Lighting Variations**: Day, night, and indoor conditions
- 🏟️ **Background Complexity**: Stadiums, practice nets, varied environments
- 🔴 **Ball States**: New and used cricket balls with varying wear

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Required Packages

```bash
pip install ultralytics opencv-python matplotlib pillow pyyaml torch
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

**requirements.txt**:
```
ultralytics>=8.0.0
opencv-python>=4.8.0
matplotlib>=3.7.0
pillow>=10.0.0
pyyaml>=6.0
torch>=2.0.0
```

## 📁 Dataset Setup

### Step 1: Download the Dataset

1. Visit the [Kaggle dataset page](https://www.kaggle.com/datasets/kushagra3204/cricket-ball-dataset-for-yolo)
2. Download the dataset (you'll need a Kaggle account)
3. Extract the downloaded archive

### Step 2: Organize Dataset Structure

The script expects the following directory structure:

```
cricket_ball_data/
├── train/
│   ├── images/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── labels/
│       ├── img001.txt
│       ├── img002.txt
│       └── ...
├── valid/
│   ├── images/
│   └── labels/
└── test/ (optional)
    ├── images/
    └── labels/
```

**Note**: The dataset from Kaggle should already be in the correct YOLOv8 format. Just ensure the folder names match the structure above.

### Step 3: Verify Dataset

The script will automatically create a `data.yaml` configuration file when you run training.

## 🎯 Quick Start

### Basic Training

```python
from cricket_ball_detector import CricketBallDetector

# Initialize detector
detector = CricketBallDetector(
    data_path='cricket_ball_data',
    model_size='n'  # Options: 'n', 's', 'm', 'l', 'x'
)

# Train the model
detector.train(
    epochs=100,
    imgsz=640,
    batch=16,
    patience=50
)

# Validate
detector.validate()
```

### Run Complete Pipeline

```bash
python cricket_ball_detector.py
```

This will:
1. Train the model for 100 epochs
2. Validate on the validation set
3. Test on sample images (if available)
4. Export the model to ONNX format

## 💡 Usage Examples

### 1. Train a Model

```python
detector = CricketBallDetector(
    data_path='cricket_ball_data',
    model_size='s'  # Small model for balance of speed and accuracy
)

results = detector.train(
    epochs=150,
    imgsz=640,
    batch=32,
    patience=50
)
```

### 2. Load Trained Model and Predict

```python
# Load pretrained model
detector = CricketBallDetector()
detector.load_trained_model('cricket_ball_detection/train/weights/best.pt')

# Predict on image
detector.predict_image('test_image.jpg', conf=0.25)

# Predict on video
detector.predict_video('cricket_match.mp4', conf=0.3)
```

### 3. Validate Model Performance

```python
metrics = detector.validate()
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

### 4. Export to Different Formats

```python
# Export to ONNX (cross-platform)
detector.export_model(format='onnx')

# Export to TensorFlow Lite (mobile)
detector.export_model(format='tflite')

# Export to CoreML (iOS)
detector.export_model(format='coreml')

# Export to TensorRT (NVIDIA GPUs)
detector.export_model(format='engine')
```

## ⚙️ Model Configuration

### Model Sizes

Choose the right model size based on your needs:

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| `n` (nano) | ⚡⚡⚡⚡⚡ | ⭐⭐⭐ | Real-time applications, embedded devices |
| `s` (small) | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Balanced speed and accuracy |
| `m` (medium) | ⚡⚡⚡ | ⭐⭐⭐⭐ | High accuracy requirements |
| `l` (large) | ⚡⚡ | ⭐⭐⭐⭐⭐ | Maximum accuracy |
| `x` (xlarge) | ⚡ | ⭐⭐⭐⭐⭐ | Best possible accuracy |

### Training Parameters

```python
detector.train(
    epochs=100,        # Number of training epochs
    imgsz=640,         # Input image size (640, 1280)
    batch=16,          # Batch size (adjust for GPU memory)
    patience=50,       # Early stopping patience
)
```

**Recommended Settings**:

- **CPU Training**: `batch=8`, `imgsz=640`, `model_size='n'`
- **GPU Training (8GB)**: `batch=16`, `imgsz=640`, `model_size='s'`
- **GPU Training (16GB+)**: `batch=32`, `imgsz=640`, `model_size='m'`

## 📤 Export Options

Supported export formats:

- **ONNX** (`onnx`): Cross-platform deployment
- **TorchScript** (`torchscript`): PyTorch production
- **TensorFlow Lite** (`tflite`): Mobile and edge devices
- **CoreML** (`coreml`): iOS and macOS
- **TensorRT** (`engine`): NVIDIA GPU optimization
- **OpenVINO** (`openvino`): Intel hardware

## 📂 Project Structure

```
cricket-ball-detection/
├── cricket_ball_detector.py      # Main training script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── cricket_ball_data/            # Dataset directory
│   ├── train/
│   ├── valid/
│   └── test/
└── cricket_ball_detection/       # Training outputs
    └── train/
        ├── weights/
        │   ├── best.pt           # Best model weights
        │   └── last.pt           # Last epoch weights
        ├── results.png           # Training curves
        ├── confusion_matrix.png
        └── val_batch_labels.jpg
```

## 🔧 Performance Tips

### GPU Training
- Use larger batch sizes (16-32)
- Enable mixed precision training for faster performance
- Use larger model sizes for better accuracy

### CPU Training
- Use smaller batch sizes (4-8)
- Start with nano or small models
- Reduce image size if needed (imgsz=416)
- Training will be significantly slower

### Data Augmentation
The script includes optimized augmentation for cricket balls:
- HSV color augmentation
- Rotation (±10°)
- Translation (±10%)
- Scaling (50%)
- Horizontal flipping
- Mosaic augmentation

### Improving Accuracy
1. Train for more epochs (150-200)
2. Use a larger model size
3. Increase image resolution (imgsz=1280)
4. Add more training data if available
5. Adjust confidence threshold during inference

## 🎯 Applications

This cricket ball detection model can power:

- **Real-time Analysis**: Player performance tracking, ball trajectory analysis
- **Automated Umpiring**: Ball tracking systems, LBW decisions
- **Broadcasting**: Live ball tracking overlays, replay analysis
- **Highlight Generation**: Automated video summarization focusing on deliveries
- **Training Tools**: Practice session analysis, bowling machine integration
- **Statistical Analysis**: Ball speed tracking, delivery pattern analysis

## 🐛 Troubleshooting

### Common Issues

**Out of Memory Error**:
```python
# Reduce batch size
detector.train(batch=8)  # or lower

# Or reduce image size
detector.train(imgsz=416)
```

**No GPU Detected**:
- Install CUDA-enabled PyTorch: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Verify GPU: `python -c "import torch; print(torch.cuda.is_available())"`

**Poor Detection Performance**:
- Lower confidence threshold: `detector.predict_image('image.jpg', conf=0.15)`
- Train for more epochs
- Use a larger model size

**Dataset Not Found**:
- Verify the `data_path` parameter matches your dataset location
- Ensure the directory structure matches the expected format

## 📈 Training Results

After training, check the results in `cricket_ball_detection/train/`:

- **results.png**: Training and validation loss curves
- **confusion_matrix.png**: Model confusion matrix
- **PR_curve.png**: Precision-Recall curve
- **F1_curve.png**: F1 score curve

## 📝 License

This project is provided as-is for educational and research purposes. Please refer to the [Kaggle dataset license](https://www.kaggle.com/datasets/kushagra3204/cricket-ball-dataset-for-yolo) for dataset usage terms.

## 🙏 Acknowledgments

- Dataset: [Kushagra3204 on Kaggle](https://www.kaggle.com/datasets/kushagra3204/cricket-ball-dataset-for-yolo)
- YOLOv8: [Ultralytics](https://github.com/ultralytics/ultralytics)

## 📧 Support

For issues or questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
3. Open an issue on the project repository

---

**Happy Training! 🏏🤖**