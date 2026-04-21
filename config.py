"""
Configuration file for the Dangerous Object Detection project.
Based on: "Dangerous Objects Detection Using Deep Learning and First Responder Drone"
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET_YAML = os.path.join(BASE_DIR, "dataset.yaml")

# ── Classes ────────────────────────────────────────────────────────────
CLASS_NAMES = ["knife", "pistol", "gun"]
NUM_CLASSES = len(CLASS_NAMES)

# ── Training hyperparameters (from the paper) ──────────────────────────
YOLO_EPOCHS = 300
YOLO_BATCH_SIZE = 32
YOLO_IMG_SIZE = 640

FRCNN_EPOCHS = 100
FRCNN_BATCH_SIZE = 4
FRCNN_LR = 0.01
FRCNN_MOMENTUM = 0.9
FRCNN_WEIGHT_DECAY = 0.0005

VGG19_EPOCHS = 100
VGG19_BATCH_SIZE = 32
VGG19_LR = 0.001

# ── Dataset split ─────────────────────────────────────────────────────
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.2

# ── Web app ────────────────────────────────────────────────────────────
UPLOAD_FOLDER = os.path.join(BASE_DIR, "webapp", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "webapp", "outputs")
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "wmv"}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB

# ── Confidence threshold ──────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5
WEBAPP_CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
