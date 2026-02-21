# AI-Powered Frame Extractor & Annotator

This project extracts frames from local video files and uses a pre-trained YOLOv8 model to automatically annotate and classify objects within those frames.

## Features
- **Local Frame Extraction**: Extracts a specific number of frames from any local video file.
- **AI Auto-Annotation**: Uses YOLOv8 to detect objects and generate annotations in YOLO format.
- **Detection Visualization**: Saves annotated images with bounding boxes and labels.

## Requirements
- Python 3.8+
- OpenCV
- Ultralytics (YOLO)
- PyTorch

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Run the main script:
   ```bash
   python sector.py
   ```
2. Enter the path to your video file.
3. Enter the number of frames to extract.
4. (Optional) Select 'y' when prompted to run AI auto-annotation.

## Output
- `extracted_frames/`: The raw frames extracted from the video.
- `annotated_frames/`: Frames with visual detection results.
- `annotated_frames/labels/`: Object detection labels in YOLO format for further training.
