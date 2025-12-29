"""
YOLOv8 Cricket Ball Detection Training Script
Complete pipeline for training a custom cricket ball detector
"""

# Install required packages (run once)
# pip install ultralytics opencv-python matplotlib pillow

import os
from pathlib import Path
import yaml
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from PIL import Image

class CricketBallDetector:
    def __init__(self, data_path='cricket_dataset', model_size='n'):
        """
        Initialize Cricket Ball Detector
        
        Args:
            data_path: Path to dataset root directory
            model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
                       n=nano (fastest), s=small, m=medium, l=large, x=extra large
        """
        self.data_path = Path(data_path)
        self.model_size = model_size
        self.model = None
        
    def prepare_dataset_config(self):
        """Create dataset configuration YAML file for YOLOv8"""
        
        # Expected directory structure:
        # cricket_dataset/
        #   ├── train/
        #   │   ├── images/
        #   │   └── labels/
        #   ├── valid/
        #   │   ├── images/
        #   │   └── labels/
        #   └── test/ (optional)
        #       ├── images/
        #       └── labels/
        
        config = {
            'path': str(self.data_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',  # Optional
            'nc': 1,  # Number of classes (cricket ball)
            'names': ['cricket_ball']  # Class names
        }
        
        config_path = self.data_path / 'data.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"✅ Dataset config created at: {config_path}")
        return config_path
    
    def train(self, epochs=100, imgsz=640, batch=16, patience=50):
        """
        Train YOLOv8 model on cricket ball dataset
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size (640 recommended)
            batch: Batch size (adjust based on GPU memory)
            patience: Early stopping patience
        """
        
        # Create data config
        config_path = self.prepare_dataset_config()
        
        # Load pretrained YOLOv8 model
        model_name = f'yolov8{self.model_size}.pt'
        print(f"\n🚀 Loading {model_name} model...")
        self.model = YOLO(model_name)
        
        # Auto-detect device (GPU or CPU)
        import torch
        device = '0' if torch.cuda.is_available() else 'cpu'
        print(f"🖥️  Using device: {device.upper()}")
        
        if device == 'cpu':
            print("⚠️  Training on CPU - this will be slower than GPU")
            print("💡 Tip: Reduce batch size if you run out of memory")
            # Reduce batch size for CPU training if not already small
            if batch > 8:
                batch = 8
                print(f"📉 Automatically reduced batch size to {batch} for CPU")
        
        # Train the model
        print(f"\n🏋️ Starting training for {epochs} epochs...")
        results = self.model.train(
            data=str(config_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            save=True,
            device=device,  # Auto-detected: GPU or CPU
            project='cricket_ball_detection',
            name='train',
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',
            verbose=True,
            seed=42,
            deterministic=True,
            single_cls=True,  # Single class detection
            # Data augmentation
            hsv_h=0.015,  # HSV-Hue augmentation
            hsv_s=0.7,    # HSV-Saturation augmentation
            hsv_v=0.4,    # HSV-Value augmentation
            degrees=10.0,  # Rotation
            translate=0.1, # Translation
            scale=0.5,     # Scaling
            shear=0.0,     # Shear
            perspective=0.0,
            flipud=0.0,    # Flip up-down
            fliplr=0.5,    # Flip left-right
            mosaic=1.0,    # Mosaic augmentation
            mixup=0.0,     # Mixup augmentation
            copy_paste=0.0
        )
        
        print("\n✅ Training completed!")
        print(f"📁 Results saved to: cricket_ball_detection/train")
        
        return results
    
    def validate(self, weights_path=None):
        """Validate the trained model"""
        
        if weights_path:
            self.model = YOLO(weights_path)
        elif not self.model:
            print("❌ No model loaded. Train first or provide weights path.")
            return
        
        config_path = self.data_path / 'data.yaml'
        
        print("\n🔍 Validating model...")
        metrics = self.model.val(data=str(config_path))
        
        print("\n📊 Validation Metrics:")
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")
        
        return metrics
    
    def predict_image(self, image_path, conf=0.25, save=True):
        """
        Run inference on a single image
        
        Args:
            image_path: Path to input image
            conf: Confidence threshold
            save: Whether to save annotated image
        """
        
        if not self.model:
            print("❌ No model loaded. Train first or load weights.")
            return
        
        print(f"\n🎯 Running inference on: {image_path}")
        results = self.model.predict(
            source=image_path,
            conf=conf,
            save=save,
            show_labels=True,
            show_conf=True,
            line_width=2
        )
        
        # Display results
        for r in results:
            img = r.plot()  # Annotated image
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            plt.figure(figsize=(12, 8))
            plt.imshow(img_rgb)
            plt.axis('off')
            plt.title(f"Cricket Ball Detection (Conf: {conf})")
            plt.tight_layout()
            plt.show()
            
            # Print detections
            boxes = r.boxes
            print(f"\n✅ Detected {len(boxes)} cricket ball(s)")
            for i, box in enumerate(boxes):
                print(f"  Ball {i+1}: Confidence={box.conf[0]:.3f}")
        
        return results
    
    def predict_video(self, video_path, conf=0.25, output_path=None):
        """
        Run inference on a video
        
        Args:
            video_path: Path to input video
            conf: Confidence threshold
            output_path: Path to save output video
        """
        
        if not self.model:
            print("❌ No model loaded. Train first or load weights.")
            return
        
        if not output_path:
            output_path = f"cricket_ball_detected_{Path(video_path).name}"
        
        print(f"\n🎥 Processing video: {video_path}")
        results = self.model.predict(
            source=video_path,
            conf=conf,
            save=True,
            stream=True,  # Stream for videos
            show_labels=True,
            show_conf=True
        )
        
        print(f"✅ Output saved to: runs/detect/predict")
        
        return results
    
    def export_model(self, format='onnx'):
        """
        Export trained model to different formats
        
        Args:
            format: Export format ('onnx', 'torchscript', 'tflite', 'coreml', etc.)
        """
        
        if not self.model:
            print("❌ No model loaded.")
            return
        
        print(f"\n📦 Exporting model to {format.upper()} format...")
        path = self.model.export(format=format)
        print(f"✅ Model exported to: {path}")
        
        return path
    
    def load_trained_model(self, weights_path):
        """Load a trained model from weights file"""
        
        print(f"\n📥 Loading model from: {weights_path}")
        self.model = YOLO(weights_path)
        print("✅ Model loaded successfully!")


def main():
    """Main training pipeline"""
    
    print("=" * 60)
    print("🏏 YOLOv8 Cricket Ball Detection Training")
    print("=" * 60)
    
    # Initialize detector with model size
    # Options: 'n' (fastest), 's', 'm', 'l', 'x' (most accurate)
    detector = CricketBallDetector(
        data_path='cricket_ball_data',
        model_size='n'  # Start with nano for fast training
    )
    
    # Step 1: Train the model
    print("\n📚 Step 1: Training Model")
    print("-" * 40)
    results = detector.train(
        epochs=100,      # Adjust based on dataset size
        imgsz=640,       # Image size
        batch=16,        # Batch size (reduce if out of memory)
        patience=50      # Early stopping patience
    )
    
    # Step 2: Validate the model
    print("\n📊 Step 2: Validating Model")
    print("-" * 40)
    metrics = detector.validate()
    
    # Step 3: Test on sample images
    print("\n🎯 Step 3: Testing on Sample Images")
    print("-" * 40)
    
    # Test on a sample image (replace with your image path)
    test_image = 'cricket_dataset/test/images/sample.jpg'
    if os.path.exists(test_image):
        detector.predict_image(test_image, conf=0.25)
    
    # Step 4: Export model (optional)
    print("\n📦 Step 4: Exporting Model")
    print("-" * 40)
    detector.export_model(format='onnx')
    
    print("\n" + "=" * 60)
    print("✅ Training Pipeline Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Check results in 'cricket_ball_detection/train' folder")
    print("2. Best weights saved as 'best.pt'")
    print("3. Use detector.predict_image() or predict_video() for inference")
    print("4. Export to other formats using detector.export_model()")


if __name__ == "__main__":
    main()


# ==================== USAGE EXAMPLES ====================

"""
# Quick Start Training:
detector = CricketBallDetector(data_path='cricket_dataset', model_size='n')
detector.train(epochs=100, imgsz=640, batch=16)

# Load Trained Model and Predict:
detector = CricketBallDetector()
detector.load_trained_model('cricket_ball_detection/train/weights/best.pt')
detector.predict_image('test_image.jpg', conf=0.25)

# Process Video:
detector.predict_video('cricket_match.mp4', conf=0.3)

# Export to Different Formats:
detector.export_model(format='onnx')     # ONNX
detector.export_model(format='tflite')   # TensorFlow Lite
detector.export_model(format='coreml')   # CoreML (iOS)
"""