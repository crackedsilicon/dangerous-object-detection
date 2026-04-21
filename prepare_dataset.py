"""
Prepare dataset from 'weapon detection.v1i.yolov5pytorch.zip'.
Source classes: 0=Grenade, 1=Knife, 2=Missile, 3=Pistol, 4=Rifle
Target classes: 0=knife, 1=pistol, 2=gun (matching the paper)
Only keeps Knife, Pistol, Rifle annotations.
"""

import os
import zipfile
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_FILE = os.path.join(BASE_DIR, "weapon detection.v1i.yolov5pytorch.zip")
DATASET_DIR = os.path.join(BASE_DIR, "datasets")

# Remap: source class -> target class
CLASS_REMAP = {1: 0, 3: 1, 4: 2}  # Knife->knife, Pistol->pistol, Rifle->gun


def main():
    # Clean output directories (images/train, labels/train, images/val, labels/val)
    for split in ["train", "val"]:
        for kind in ["images", "labels"]:
            d = os.path.join(DATASET_DIR, kind, split)
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)

    print(f"Extracting: {os.path.basename(ZIP_FILE)}")
    with zipfile.ZipFile(ZIP_FILE, "r") as zf:
        all_names = set(zf.namelist())
        # zip has train/ and valid/ splits
        split_map = {"train": "train", "valid": "val"}

        for zip_split, our_split in split_map.items():
            label_prefix = f"{zip_split}/labels/"
            label_files = [n for n in all_names
                           if n.startswith(label_prefix) and n.endswith(".txt")]

            extracted = 0
            for lf in label_files:
                content = zf.read(lf).decode().strip()
                if not content:
                    continue

                # Remap labels — keep only Knife/Pistol/Rifle
                new_lines = []
                for line in content.split("\n"):
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        if cls in CLASS_REMAP:
                            parts[0] = str(CLASS_REMAP[cls])
                            new_lines.append(" ".join(parts))

                if not new_lines:
                    continue

                stem = os.path.splitext(os.path.basename(lf))[0]

                # Find and copy the image
                img_copied = False
                for ext in [".jpg", ".jpeg", ".png"]:
                    img_name = f"{zip_split}/images/{stem}{ext}"
                    if img_name in all_names:
                        img_data = zf.read(img_name)
                        with open(os.path.join(DATASET_DIR, "images", our_split, stem + ext), "wb") as f:
                            f.write(img_data)
                        img_copied = True
                        break

                if not img_copied:
                    continue

                # Write remapped label
                with open(os.path.join(DATASET_DIR, "labels", our_split, os.path.basename(lf)), "w") as f:
                    f.write("\n".join(new_lines) + "\n")
                extracted += 1

            print(f"  {our_split}: {extracted} images with knife/pistol/rifle annotations")

    # Summary
    for split in ["train", "val"]:
        imgs = len(os.listdir(os.path.join(DATASET_DIR, "images", split)))
        lbls = len(os.listdir(os.path.join(DATASET_DIR, "labels", split)))
        print(f"  {split}: {imgs} images, {lbls} labels")
    print("\nClasses: 0=knife, 1=pistol, 2=gun")


if __name__ == "__main__":
    main()
