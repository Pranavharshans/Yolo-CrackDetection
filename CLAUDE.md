# CLAUDE.md — YOLO Crack Detection

Infrastructure crack detection and segmentation using YOLOv11.

## Files

- `interface.py` — Streamlit web app: file upload, YOLO inference, result display
- `run.py` — CLI inference: loads model, runs on test image, displays with OpenCV
- `trialsAndResults.md` — validation metrics across model sizes and epoch counts

## Usage

```bash
streamlit run interface.py   # Web UI
python run.py                # CLI
```

## Model

Uses YOLOv11 (Ultralytics). Update the model path (`model-path` placeholder) in both scripts to point to a trained `.pt` checkpoint.

## Key dependency

`ultralytics` — provides the YOLOv11 model and inference utilities.
