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

## Dataset

The project utilizes a custom weapon detection dataset containing 9,333 images. The dataset was obtained from Roboflow and exported in YOLOv5 PyTorch format.
- **Reference Dataset:** [Weapon Detection Dataset on Roboflow](https://universe.roboflow.com/search?q=weapon%20detection) (matches `weapon detection.v1i.yolov5pytorch.zip`)
- **Classes:** 0: Knife, 1: Pistol, 2: Gun

## Usage & How to Run

### 1. Setup & Installation
```bash
# Clone the repository
git clone https://github.com/crackedsilicon/dangerous-object-detection.git
cd dangerous-object-detection

# Create and activate virtual environment (optional but recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Running the Web Application (Inference)
The project includes a Flask-based web interface to upload and test videos (supports both Color and IR video modes).
```bash
python webapp/app.py
```
Then, open your browser and navigate to `http://127.0.0.1:5000/`.

### 3. Training & Evaluation (Jupyter Notebook)
To view the full pipeline, training analysis, and modifications, open the main Jupyter notebook:
```bash
jupyter notebook Dangerous_Object_Detection.ipynb
```
*(Alternatively, you can run training via the CLI using `python main.py --train`)*

## Experimental Results

We evaluated four models within a constrained training budget (~4 hours, RTX 4060 GPU) to analyze early convergence and the impact of our modifications.

### 1. Baseline Model Comparison
At 30 epochs, **YOLOv8** slightly outperformed **YOLOv5s**, achieving **~90.8% of the paper's 300-epoch color performance** in just 10% of the training time.

| Model | Epochs | mAP50 | Precision | Recall |
|-------|:---:|:---:|:---:|:---:|
| **YOLOv8** | 30 | **0.741** | 0.786 | 0.675 |
| **YOLOv5s** | 30 | 0.727 | **0.801** | 0.628 |
| **Faster R-CNN** | 10 | 0.582 | 0.499 | 0.698 |
| **VGG19 (Classifier)** | 10 | 0.849 (Acc)* | 0.825 | 0.855 |

*\*VGG19 measures image classification accuracy, not detection mAP.*

### 2. Impact of Our Modifications
By applying advanced data augmentations (Albumentations simulating drone conditions) and Mosaic/MixUp training, our **Enhanced YOLOv5s** model achieved a massive performance jump, effectively **doubling training efficiency**.

| Model | Epochs | mAP50 | Precision | Recall |
|---|:---:|:---:|:---:|:---:|
| Baseline YOLOv5s | 15 | 0.569 | 0.660 | 0.504 |
| **Enhanced YOLOv5s (Ours)** | 15 | **0.706** | **0.763** | **0.631** |
| *Improvement* | - | **+24.1%** | **+15.6%** | **+25.3%** |

*(For full details, convergence metrics, and analysis, see [ANALYSIS_REPORT.md](ANALYSIS_REPORT.md))*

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
