# Dangerous Object Detection Using Deep Learning and First Responder Drone

## Overview

This project implements the research paper:

> **"Dangerous Objects Detection Using Deep Learning and First Responder Drone"**  
> AlJundi et al., International Journal of Digital Crime and Forensics, Volume 16, 2024

The system detects dangerous objects (guns, pistols, knives) from drone/CCTV footage using deep learning models, designed for law enforcement Drone as First Responder (DFR) applications.

## Paper Summary

The paper evaluates **4 deep learning models** on a dataset collected from drone cameras (both color and infrared) in low-light conditions:

| Model | mAP50 (Color) | mAP50 (IR) | Training Time |
|-------|:---:|:---:|:---:|
| **YOLOv5s** | **0.949** | **0.964** | 0.52 / 1.98 hrs |
| YOLOv8 | 0.816 | 0.940 | 0.46 / 0.84 hrs |
| Faster R-CNN | 0.680 | 0.750 | 6.25 / 0.77 hrs |
| VGG19 | Poor | Poor | N/A |

**Key Finding**: YOLOv5s achieved the best performance despite being an older model, because the dataset was small and YOLOv5s has fewer parameters.

## Our Modification

Beyond replicating the paper, we add **three enhancements**:

1. **Advanced Data Augmentation**: Using Albumentations with drone-specific augmentations (motion blur, low-light simulation, IR conversion, occlusion simulation)
2. **Ensemble Detection**: Weighted Boxes Fusion (WBF) combining YOLOv5s + YOLOv8 predictions for improved accuracy
3. **Enhanced Training**: Mosaic + MixUp augmentation during YOLOv5s training

These modifications address the paper's identified limitation of limited training data.

## Project Structure

```
mini_project/
├── Dangerous_Object_Detection.ipynb   # Main Jupyter notebook (full pipeline)
├── config.py                          # Configuration & hyperparameters
├── dataset.yaml                       # YOLO dataset configuration
├── main.py                            # CLI pipeline runner (self-contained)
├── download_dataset.py                # Dataset download / synthetic generator
├── requirements.txt                   # Python dependencies
├── README.md
├── datasets/                          # Training/validation data
│   ├── train/images/
│   ├── train/labels/
│   ├── val/images/
│   └── val/labels/
├── models/                            # Saved model weights
├── results/                           # Training results & plots
└── webapp/                            # Flask web application
    ├── app.py
    ├── templates/
    └── static/
```

## Two Ways to Run

### A. Jupyter Notebook (recommended)

Open `Dangerous_Object_Detection.ipynb` — it contains the complete pipeline with
explanations: dataset preparation, all 4 model trainings, evaluation &
comparison with the paper, our modifications, and the web app.

### B. Command Line (main.py)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create a dataset
python main.py --prepare                     # synthetic dataset (testing)
python download_dataset.py --api_key KEY     # real dataset from Roboflow

# 3. Train all 4 models
python main.py --train

# 4. Train specific models
python main.py --train yolov5s yolov8

# 5. Launch the web app
python main.py --webapp

# 6. Run everything (prepare + train)
python main.py --all
```

## Detection Classes

| Class ID | Object | Description |
|:---:|--------|-------------|
| 0 | Knife | Bladed weapons |
| 1 | Pistol | Handguns |
| 2 | Gun | Rifles & firearms |

## Hyperparameters (from Paper)

| Parameter | YOLOv5s/v8 | Faster R-CNN | VGG19 |
|-----------|:---:|:---:|:---:|
| Epochs | 300 | 100 | 100 |
| Batch Size | 32 | 4 | 32 |
| Image Size | 640×640 | - | 224×224 |
| Learning Rate | auto | 0.01 | 0.001 |
| Optimizer | auto | SGD | Adam |

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended, not required)
- 8GB+ RAM

## Reference

```bibtex
@article{aljundi2024dangerous,
  title={Dangerous Objects Detection Using Deep Learning and First Responder Drone},
  author={AlJundi, Zeyad and Alsubaie, Saad and Faheem, Muhammad H. and 
          Almarashi, Raha Mosleh and Qazi, Emad-ul-Haq and Kim, Jong Hyuk},
  journal={International Journal of Digital Crime and Forensics},
  volume={16},
  number={1},
  year={2024},
  publisher={IGI Global}
}
```
