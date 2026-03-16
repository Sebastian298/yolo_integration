# YOLO Real-Time Object Detection System

Real-time object detection system using a webcam, YOLO (Ultralytics), and Flask.

## Requirements

- Python 3.10+
- Webcam
- Virtual environment (recommended)

## Installation

```bash
# Create and activate virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Open your browser at `http://localhost:5000`. The webcam starts automatically and displays live detections with real-time metrics.

## Features

- **Real-time detection**: YOLOv8n for fast inference
- **Web interface**: Dashboard with live video, metrics, and controls
- **Metrics**: FPS, precision, recall, F1, TP/FP/FN, per-class breakdown
- **Recording**: Saves video with detections to `recordings/`
- **Reports**: Exports JSON and CSV with session statistics to `reports/`

## Project Structure

```
yolo_integration/
├── app.py              # Flask entry point
├── requirements.txt
├── src/
│   ├── detector.py     # YOLO wrapper
│   ├── video_stream.py # Webcam capture and MJPEG streaming
│   ├── metrics.py      # Precision, recall, FP/FN
│   ├── recorder.py     # Video recording
│   └── report.py       # Report generation
├── static/             # CSS and JavaScript
├── templates/          # HTML
├── tests/              # Unit tests
└── docs/               # Documentation
```
## Tests

```bash
pytest tests/ -v
```

## License

Academic project.
