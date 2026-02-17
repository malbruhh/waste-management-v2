from ultralytics import YOLO
import argparse
import os
from pathlib import Path

def train_yolo(epochs=50, batch=16, imgsz=640, device=None):
    model_name = "yolo11n.pt" 
    
    print(f"Loading {model_name}...")
    try:
        model = YOLO(model_name)
    except Exception as e:
        print(f"Error loading {model_name}: {e}. Fallback to yolov8n.pt if v11 not found.")
        raise e

    print("Starting training...")
    try:
        results = model.train(
            data="data/dataset_yolo.yaml", 
            epochs=epochs, 
            imgsz=imgsz, 
            batch=batch,
            patience=10,
            project="backend/app/models/yolo_v11",
            name="waste_detection",
            exist_ok=True,
            device=device
        )
        print("Training complete.")
        print(f"Best model saved at: backend/app/models/yolo_v11/waste_detection/weights/best.pt")
        
    except Exception as e:
        print(f"Training failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 for Waste Detection")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, 0, 1, etc.)")
    
    args = parser.parse_args()
    
    train_yolo(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=args.device)
