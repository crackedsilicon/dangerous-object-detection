"""
Main Runner Script
------------------
Orchestrates the full pipeline via subprocess calls.
All model logic lives in the Jupyter notebook; this script handles
dataset creation, training dispatch, and the web app.

Usage:
  python main.py --all              # Run everything
  python main.py --prepare          # Create a synthetic dataset
  python main.py --download         # Download real dataset from Roboflow
  python main.py --train            # Train all 4 models
  python main.py --train yolov5s    # Train a specific model
  python main.py --webapp           # Launch web app
"""

import os
import sys
import argparse
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import (
    DATASET_DIR, DATASET_YAML, MODELS_DIR, RESULTS_DIR,
    CLASS_NAMES, NUM_CLASSES,
    YOLO_EPOCHS, YOLO_BATCH_SIZE, YOLO_IMG_SIZE,
    FRCNN_EPOCHS, FRCNN_BATCH_SIZE, FRCNN_LR, FRCNN_MOMENTUM, FRCNN_WEIGHT_DECAY,
    VGG19_EPOCHS, VGG19_BATCH_SIZE, VGG19_LR,
)


# ── helpers ────────────────────────────────────────────────────────────

def _ensure_dirs():
    for d in [DATASET_DIR, MODELS_DIR, RESULTS_DIR]:
        os.makedirs(d, exist_ok=True)


def _python():
    return sys.executable


# ── pipeline steps ─────────────────────────────────────────────────────

def prepare_data(num_samples=200):
    """Create a synthetic dataset for testing."""
    print("\n" + "=" * 60)
    print("  STEP 1: Dataset Preparation (Synthetic)")
    print("=" * 60)
    subprocess.run(
        [_python(), os.path.join(BASE_DIR, "download_dataset.py"),
         "--synthetic", "--num_images", str(num_samples)],
        check=True,
    )


def download_data(api_key=None):
    """Download a real dataset from Roboflow."""
    print("\n" + "=" * 60)
    print("  STEP 1: Dataset Download (Roboflow)")
    print("=" * 60)
    cmd = [_python(), os.path.join(BASE_DIR, "download_dataset.py")]
    if api_key:
        cmd += ["--api_key", api_key]
    subprocess.run(cmd, check=True)


def train_models(models=None):
    """Train selected models."""
    if models is None:
        models = ["yolov5s", "yolov8", "faster_rcnn", "vgg19"]

    print("\n" + "=" * 60)
    print("  STEP 2: Model Training")
    print("=" * 60)

    if "yolov5s" in models:
        print("\n--- Training YOLOv5s ---")
        _train_yolov5s()

    if "yolov8" in models:
        print("\n--- Training YOLOv8 ---")
        _train_yolov8()

    if "faster_rcnn" in models:
        print("\n--- Training Faster R-CNN ---")
        _train_faster_rcnn()

    if "vgg19" in models:
        print("\n--- Training VGG19 ---")
        _train_vgg19()


def _train_yolov5s():
    from ultralytics import YOLO
    model = YOLO("yolov5su.pt")
    model.train(
        data=DATASET_YAML,
        epochs=YOLO_EPOCHS,
        batch=YOLO_BATCH_SIZE,
        imgsz=YOLO_IMG_SIZE,
        project=os.path.join(RESULTS_DIR, "yolov5s"),
        name="train",
        exist_ok=True,
    )
    best = os.path.join(RESULTS_DIR, "yolov5s", "train", "weights", "best.pt")
    if os.path.exists(best):
        import shutil
        shutil.copy2(best, os.path.join(MODELS_DIR, "yolov5s_best.pt"))
        print("  Saved best model to models/yolov5s_best.pt")


def _train_yolov8():
    from ultralytics import YOLO
    model = YOLO("yolov8s.pt")
    model.train(
        data=DATASET_YAML,
        epochs=YOLO_EPOCHS,
        batch=YOLO_BATCH_SIZE,
        imgsz=YOLO_IMG_SIZE,
        project=os.path.join(RESULTS_DIR, "yolov8"),
        name="train",
        exist_ok=True,
    )
    best = os.path.join(RESULTS_DIR, "yolov8", "train", "weights", "best.pt")
    if os.path.exists(best):
        import shutil
        shutil.copy2(best, os.path.join(MODELS_DIR, "yolov8_best.pt"))
        print("  Saved best model to models/yolov8_best.pt")


def _train_faster_rcnn():
    import torch
    import torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torch.utils.data import DataLoader, Dataset
    import cv2
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class WeaponDataset(Dataset):
        def __init__(self, split="train"):
            self.img_dir = os.path.join(DATASET_DIR, split, "images")
            self.lbl_dir = os.path.join(DATASET_DIR, split, "labels")
            self.images = sorted([f for f in os.listdir(self.img_dir)
                                  if f.endswith((".jpg", ".png"))])

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_path = os.path.join(self.img_dir, self.images[idx])
            lbl_path = os.path.join(self.lbl_dir,
                                    os.path.splitext(self.images[idx])[0] + ".txt")

            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

            boxes, labels = [], []
            if os.path.exists(lbl_path):
                with open(lbl_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:5])
                        x1 = (cx - bw / 2) * w
                        y1 = (cy - bh / 2) * h
                        x2 = (cx + bw / 2) * w
                        y2 = (cy + bh / 2) * h
                        boxes.append([x1, y1, x2, y2])
                        labels.append(cls + 1)  # 0 is background in FRCNN

            if len(boxes) == 0:
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                labels = torch.zeros((0,), dtype=torch.int64)
            else:
                boxes = torch.tensor(boxes, dtype=torch.float32)
                labels = torch.tensor(labels, dtype=torch.int64)

            target = {"boxes": boxes, "labels": labels}
            return img_t, target

    def collate_fn(batch):
        return tuple(zip(*batch))

    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)
    model.to(device)

    train_ds = WeaponDataset("train")
    train_loader = DataLoader(train_ds, batch_size=FRCNN_BATCH_SIZE,
                              shuffle=True, collate_fn=collate_fn)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=FRCNN_LR,
                                momentum=FRCNN_MOMENTUM,
                                weight_decay=FRCNN_WEIGHT_DECAY)

    model.train()
    for epoch in range(FRCNN_EPOCHS):
        total_loss = 0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            total_loss += losses.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{FRCNN_EPOCHS}  Loss: {total_loss/len(train_loader):.4f}")

    save_path = os.path.join(MODELS_DIR, "faster_rcnn_best.pt")
    torch.save(model.state_dict(), save_path)
    print(f"  Saved Faster R-CNN to {save_path}")


def _train_vgg19():
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from torch.utils.data import DataLoader, Dataset
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class ClsDataset(Dataset):
        def __init__(self, split, transform):
            self.img_dir = os.path.join(DATASET_DIR, split, "images")
            self.lbl_dir = os.path.join(DATASET_DIR, split, "labels")
            self.images = sorted([f for f in os.listdir(self.img_dir)
                                  if f.endswith((".jpg", ".png"))])
            self.transform = transform

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_path = os.path.join(self.img_dir, self.images[idx])
            lbl_path = os.path.join(self.lbl_dir,
                                    os.path.splitext(self.images[idx])[0] + ".txt")
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            from PIL import Image
            img = Image.fromarray(img)
            img = self.transform(img)

            label = 0
            if os.path.exists(lbl_path):
                with open(lbl_path) as f:
                    first = f.readline().strip()
                    if first:
                        label = int(first.split()[0])
            return img, label

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = ClsDataset("train", transform)
    val_ds = ClsDataset("val", transform)
    train_loader = DataLoader(train_ds, batch_size=VGG19_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=VGG19_BATCH_SIZE)

    model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=VGG19_LR)

    best_acc = 0
    for epoch in range(VGG19_EPOCHS):
        model.train()
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, preds = out.max(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / max(total, 1) * 100

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{VGG19_EPOCHS}  Loss: {total_loss/len(train_loader):.4f}  Val Acc: {acc:.1f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "vgg19_best.pt"))

    print(f"  Best VGG19 accuracy: {best_acc:.1f}%")


def launch_webapp():
    """Launch the Flask web application."""
    print("\n" + "=" * 60)
    print("  Web Application")
    print("=" * 60)
    print("  Starting Flask web application...")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 60)

    import importlib
    webapp_dir = os.path.join(BASE_DIR, "webapp")
    sys.path.insert(0, webapp_dir)
    app_module = importlib.import_module("app")
    app_module.app.run(debug=True, host="127.0.0.1", port=5000)


# ── main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Dangerous Object Detection - Full Pipeline Runner"
    )
    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    parser.add_argument("--prepare", action="store_true",
                        help="Create synthetic dataset for testing")
    parser.add_argument("--download", action="store_true",
                        help="Download real dataset from Roboflow")
    parser.add_argument("--api_key", type=str, default=None,
                        help="Roboflow API key")
    parser.add_argument("--train", nargs="*",
                        help="Train models (yolov5s yolov8 faster_rcnn vgg19)")
    parser.add_argument("--webapp", action="store_true", help="Launch web app")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of synthetic images")
    args = parser.parse_args()

    _ensure_dirs()

    print("=" * 60)
    print("  DANGEROUS OBJECT DETECTION USING DEEP LEARNING")
    print("  AND FIRST RESPONDER DRONE")
    print("-" * 60)
    print("  Based on: AlJundi et al., IJDCF 2024")
    print("  Models: YOLOv5s | YOLOv8 | Faster R-CNN | VGG19")
    print("=" * 60)

    if args.all:
        prepare_data(args.num_samples)
        train_models()
        print("\n  Full pipeline complete! Run --webapp to launch the web app.")
    elif args.prepare:
        prepare_data(args.num_samples)
    elif args.download:
        download_data(args.api_key)
    elif args.train is not None:
        models = args.train if args.train else None
        train_models(models)
    elif args.webapp:
        launch_webapp()
    else:
        parser.print_help()
        print("\n  Quick Start:")
        print("    1. python main.py --prepare              # Create synthetic dataset")
        print("    1b. python main.py --download             # OR download real dataset")
        print("    2. python main.py --train                 # Train all 4 models")
        print("    3. python main.py --train yolov5s yolov8  # Train specific models")
        print("    4. python main.py --webapp                # Launch web app")
        print("    OR: python main.py --all                  # Run steps 1-2")


if __name__ == "__main__":
    main()
