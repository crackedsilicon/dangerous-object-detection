"""
Download Dataset for Dangerous Object Detection
------------------------------------------------
Since the paper's dataset (custom drone footage from Hail, Saudi Arabia)
is not publicly available, this script downloads open-source weapon
detection datasets from Roboflow as an alternative.

Usage:
    python download_dataset.py                    # Download with Roboflow API
    python download_dataset.py --api_key YOUR_KEY # Use your own Roboflow API key
"""

import os
import argparse
import shutil
import zipfile
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")


def download_with_roboflow(api_key: str):
    """Download weapon detection dataset using Roboflow Python SDK."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        import subprocess
        subprocess.check_call(
            ["pip", "install", "roboflow"],
            stdout=subprocess.DEVNULL,
        )
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)

    # Weapon detection dataset (knives, guns, pistols)
    print("\n[1/2] Downloading weapon detection dataset from Roboflow...")
    project = rf.workspace("weapons-ho4ey").project("weapon-detection-pxaak")
    version = project.version(1)
    ds = version.download("yolov5", location=os.path.join(DATASET_DIR, "roboflow_raw"))

    print("[2/2] Reorganising into project structure...")
    _reorganise_yolo(os.path.join(DATASET_DIR, "roboflow_raw"))
    print("\nDataset ready at:", DATASET_DIR)


def _reorganise_yolo(src_root: str):
    """Reorganise a Roboflow YOLO download into the project's expected layout."""
    for split in ("train", "valid", "test"):
        src_split = os.path.join(src_root, split)
        if not os.path.isdir(src_split):
            continue

        dst_split = "val" if split == "valid" else split
        img_dst = os.path.join(DATASET_DIR, dst_split, "images")
        lbl_dst = os.path.join(DATASET_DIR, dst_split, "labels")
        os.makedirs(img_dst, exist_ok=True)
        os.makedirs(lbl_dst, exist_ok=True)

        # Images
        img_src = os.path.join(src_split, "images")
        if os.path.isdir(img_src):
            for f in os.listdir(img_src):
                shutil.copy2(os.path.join(img_src, f), img_dst)

        # Labels
        lbl_src = os.path.join(src_split, "labels")
        if os.path.isdir(lbl_src):
            for f in os.listdir(lbl_src):
                shutil.copy2(os.path.join(lbl_src, f), lbl_dst)

    # Remove raw download
    shutil.rmtree(src_root, ignore_errors=True)


def create_synthetic_dataset(num_images: int = 200):
    """
    Create a small synthetic dataset for testing the pipeline
    when no real dataset is available.
    """
    import numpy as np

    try:
        import cv2
    except ImportError:
        import subprocess
        subprocess.check_call(
            ["pip", "install", "opencv-python"],
            stdout=subprocess.DEVNULL,
        )
        import cv2

    CLASS_NAMES = ["knife", "pistol", "gun"]
    np.random.seed(42)

    for split, count in [("train", int(num_images * 0.8)),
                         ("val", int(num_images * 0.2))]:
        img_dir = os.path.join(DATASET_DIR, split, "images")
        lbl_dir = os.path.join(DATASET_DIR, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for i in range(count):
            # Random aerial-style background
            h, w = 640, 640
            img = np.random.randint(40, 180, (h, w, 3), dtype=np.uint8)
            img = cv2.GaussianBlur(img, (15, 15), 5)

            # Add 1-3 objects
            n_obj = np.random.randint(1, 4)
            labels = []
            for _ in range(n_obj):
                cls = np.random.randint(0, len(CLASS_NAMES))
                bw = np.random.randint(40, 200)
                bh = np.random.randint(30, 150)
                cx = np.random.randint(bw // 2, w - bw // 2)
                cy = np.random.randint(bh // 2, h - bh // 2)

                color = [(200, 200, 200), (100, 100, 255), (50, 50, 200)][cls]
                x1, y1 = cx - bw // 2, cy - bh // 2
                x2, y2 = cx + bw // 2, cy + bh // 2
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)

                # YOLO label: class cx cy w h (normalised)
                labels.append(f"{cls} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}")

            fname = f"{split}_{i:04d}"
            cv2.imwrite(os.path.join(img_dir, f"{fname}.jpg"), img)
            with open(os.path.join(lbl_dir, f"{fname}.txt"), "w") as f:
                f.write("\n".join(labels))

    print(f"Synthetic dataset with {num_images} images created at: {DATASET_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Download / create dataset")
    parser.add_argument("--api_key", type=str, default=None,
                        help="Roboflow API key (get free at roboflow.com)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Create a small synthetic dataset instead")
    parser.add_argument("--num_images", type=int, default=200,
                        help="Number of synthetic images to create")
    args = parser.parse_args()

    os.makedirs(DATASET_DIR, exist_ok=True)

    if args.synthetic:
        create_synthetic_dataset(args.num_images)
    elif args.api_key:
        download_with_roboflow(args.api_key)
    else:
        print("No Roboflow API key provided.")
        print("Creating a synthetic dataset for testing...\n")
        create_synthetic_dataset(args.num_images)
        print("\nTo download a real dataset, run:")
        print("  python download_dataset.py --api_key YOUR_ROBOFLOW_API_KEY")
        print("\nGet a free API key at: https://roboflow.com")


if __name__ == "__main__":
    main()
