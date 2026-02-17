import os
import shutil
import random
import cv2
import numpy as np
from pathlib import Path
import yaml

# Configuration
# Paths relative to this script (backend/training/ml/convert_to_yolo.py)
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
YOLO_DATA_DIR = BASE_DIR / "data" / "yolo_v11"
TARGET_CLASSES = ["paper", "plastic", "organic"]  # Strict filtering
VAL_SPLIT = 0.2
MIN_CONTOUR_AREA = 5000  # Minimum area to consider as valid object

def setup_directories():
    for split in ["train", "val"]:
        (YOLO_DATA_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (YOLO_DATA_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

def get_yolo_bbox(img_path):
    """
    Generate YOLO format bounding box (class_id, x_center, y_center, width, height)
    using contour detection.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    
    h, w = img.shape[:2]
    
    # Preprocessing for contour detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding to handle different lighting
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Morphological operations to close gaps
    kernel = np.ones((5, 5), np.uint8)
    dilation = cv2.dilate(thresh, kernel, iterations=2)
    erosion = cv2.erode(dilation, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(erosion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return (0.5, 0.5, 0.9, 0.9) 
    
    # Find largest contour
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    
    if area < MIN_CONTOUR_AREA:
        return (0.5, 0.5, 0.9, 0.9)

    # Get bounding box
    x, y, w_box, h_box = cv2.boundingRect(c)
    
    # Normalize to YOLO format
    x_center = (x + w_box / 2) / w
    y_center = (y + h_box / 2) / h
    width = w_box / w
    height = h_box / h
    
    return (x_center, y_center, width, height)

def process_data():
    setup_directories()
    
    print(f"Searching for classes: {TARGET_CLASSES} in {RAW_DATA_DIR}...")
    
    # Use rglob to find all directories, then filter by name
    all_dirs = [p for p in RAW_DATA_DIR.rglob("*") if p.is_dir()]
    
    class_map = {name: i for i, name in enumerate(TARGET_CLASSES)}
    class_images = {name: [] for name in TARGET_CLASSES}

    for directory in all_dirs:
        dir_name = directory.name.lower()
        if dir_name in TARGET_CLASSES:
            print(f"Found class folder: {directory}")
            # Collect images
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                for img_path in directory.glob(ext):
                    class_images[dir_name].append(img_path)

    total_images = 0
    for cls, imgs in class_images.items():
        print(f"Class '{cls}': {len(imgs)} images")
        total_images += len(imgs)
        
        # Shuffle and split
        random.shuffle(imgs)
        split_idx = int(len(imgs) * (1 - VAL_SPLIT))
        train_imgs = imgs[:split_idx]
        val_imgs = imgs[split_idx:]
        
        for img_set, split in [(train_imgs, "train"), (val_imgs, "val")]:
            for img_path in img_set:
                bbox = get_yolo_bbox(img_path)
                if not bbox:
                    continue
                
                class_id = class_map[cls]
                xc, yc, w, h = bbox
                
                # Copy image
                target_img_name = f"{cls}_{img_path.name}"
                target_img_path = YOLO_DATA_DIR / split / "images" / target_img_name
                shutil.copy(img_path, target_img_path)
                
                # Create label file
                label_name = target_img_path.stem + ".txt"
                label_path = YOLO_DATA_DIR / split / "labels" / label_name
                
                with open(label_path, "w") as f:
                    f.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    print(f"Processing complete. Total images processed: {total_images}")
    create_yaml_config()

def create_yaml_config():
    yaml_content = {
        "train": str((YOLO_DATA_DIR / "train" / "images").absolute()),
        "val": str((YOLO_DATA_DIR / "val" / "images").absolute()),
        "nc": len(TARGET_CLASSES),
        "names": TARGET_CLASSES
    }
    
    yaml_path = BASE_DIR / "data" / "dataset_yolo.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    print(f"Created YOLO config at {yaml_path}")

if __name__ == "__main__":
    process_data()
