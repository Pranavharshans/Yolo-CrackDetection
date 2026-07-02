# YOLO Crack Detection

Crack detection and segmentation using YOLOv11. Designed for automated infrastructure inspection — roads, bridges, and buildings — with a Streamlit web interface for image upload and visualization.

## Features

- Crack segmentation using YOLOv11 (both `s` and `m` model variants)
- Streamlit web interface for image upload and real-time inference
- Standalone CLI inference script
- Bounding box and mask overlay visualization

## Setup

```bash
git clone https://github.com/Pranavharshans/Yolo-CrackDetection.git
cd Yolo-CrackDetection
pip install ultralytics opencv-python streamlit pillow numpy
```

Place your trained YOLO model (`.pt` file) in the project directory and update the model path in `interface.py` or `run.py`.

## Usage

### Streamlit Web Interface

```bash
streamlit run interface.py
```

Upload an image (JPG/PNG) and view detected cracks with bounding boxes and segmentation masks.

### CLI Inference

```bash
python run.py
```

Runs inference on a specified test image and displays the result using OpenCV.

## Benchmark Results

Validation results comparing YOLOv11s-seg vs YOLOv11m-seg across different epoch counts.

### YOLOv11s-seg

| Epochs | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
|--------|-----------|-------------|------------|---------------|
| 3 | 23.3% | 7.9% | 21.9% | 5.1% |
| 10 | 77.4% | 56.1% | 59.9% | 21.3% |
| 20 | 79.9% | 61.2% | 65.3% | 22.1% |
| **30** | **80.1%** | **63.5%** | **66.2%** | **22.2%** |

### YOLOv11m-seg

| Epochs | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
|--------|-----------|-------------|------------|---------------|
| 3 | 25.6% | 11.2% | 10.1% | 2.4% |
| 10 | 77.6% | 55.9% | 63.9% | 21.3% |
| 20 | 80.1% | 60.9% | 62.2% | 21.7% |
| **30** | **80.1%** | **63.4%** | **66.2%** | **22.2%** |

Full results in [trialsAndResults.md](trialsAndResults.md).

## Project Structure

```
Yolo-CrackDetection/
├── interface.py          # Streamlit web app
├── run.py                # CLI inference script
├── trialsAndResults.md   # Detailed validation metrics
└── README.md             # This file
```
