# YOLO Real-Time Object Detection System

## Overview

This system provides a web-based interface for real-time object detection using
a webcam. It leverages the YOLOv8n model from Ultralytics for inference, Flask
for the web server, and OpenCV for video capture and frame processing.

The application satisfies three main requirements:

1. **YOLO Implementation** - Real-time detection optimized for video with
   multi-object support.
2. **User Interface** - Web dashboard with live video, real-time metrics, and
   recording controls.
3. **Results Analysis** - Precision/recall estimation, false positive/negative
   tracking, and exportable performance reports.

---

## Architecture

```mermaid
flowchart TB
    subgraph browser [Browser]
        UI["index.html"]
        JS["app.js - Polling and Controls"]
    end

    subgraph flask [Flask Backend]
        App["app.py"]
        VS["VideoStream"]
        OD["ObjectDetector"]
        MT["MetricsTracker"]
        VR["VideoRecorder"]
        RG["ReportGenerator"]
    end

    subgraph model [Model]
        YOLO["YOLOv8n"]
    end

    UI -->|"GET /"| App
    JS -->|"GET /video_feed"| VS
    VS --> OD
    OD --> YOLO
    VS --> MT
    VS --> VR
    JS -->|"GET /api/metrics"| MT
    JS -->|"POST /api/record/*"| VR
    JS -->|"GET /api/report"| RG
    RG --> MT
```

## Data Flow

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as Flask
    participant V as VideoStream
    participant D as ObjectDetector
    participant M as MetricsTracker
    participant R as VideoRecorder

    B->>F: GET /video_feed
    loop Every frame
        V->>V: Capture frame from webcam
        V->>D: detect(frame)
        D-->>V: List of Detection objects
        V->>M: update(detections)
        V->>R: write_frame(annotated)
        V-->>F: MJPEG encoded frame
        F-->>B: Streaming response
    end

    B->>F: GET /api/metrics
    F->>M: to_dict()
    M-->>F: JSON metrics
    F-->>B: Response
```

## Key Components

### ObjectDetector (`src/detector.py`)

Wraps the Ultralytics YOLO model. Loads `yolov8n.pt` (the nano variant for
maximum speed). Exposes a `detect(frame)` method that returns a list of
`Detection` dataclass instances containing class ID, class name, confidence
score, and bounding box coordinates.

### VideoStream (`src/video_stream.py`)

Manages the OpenCV `VideoCapture` lifecycle. For each frame it runs detection,
draws annotations, updates metrics, optionally records, and encodes the result
as a JPEG for MJPEG streaming.

### MetricsTracker (`src/metrics.py`)

Thread-safe accumulator for detection statistics. Computes precision and recall
using a confidence-based heuristic:

- **True Positives**: Detections with confidence >= 0.65.
- **False Positives**: Detections with confidence < 0.65.
- **False Negatives**: Estimated from drops in object count between consecutive
  frames.

Also tracks FPS, per-class distribution, and average confidence per class.

### VideoRecorder (`src/recorder.py`)

Thread-safe wrapper around `cv2.VideoWriter`. Writes annotated frames to an MP4
file in the `recordings/` directory when recording is active.

### ReportGenerator (`src/report.py`)

Builds JSON and CSV reports from the metrics tracker. Reports include a session
summary (total frames, detections, precision, recall, F1, FPS) and a
frame-by-frame timeline.

## Endpoints

| Route               | Method | Description                          |
| ------------------- | ------ | ------------------------------------ |
| `/`                 | GET    | Main dashboard page                  |
| `/video_feed`       | GET    | MJPEG video stream with detections   |
| `/api/metrics`      | GET    | Current session metrics (JSON)       |
| `/api/record/start` | POST   | Start recording annotated video      |
| `/api/record/stop`  | POST   | Stop recording                       |
| `/api/report`       | GET    | Download JSON performance report     |
| `/api/report/csv`   | GET    | Download CSV performance report      |
| `/api/config`       | POST   | Update confidence threshold          |
| `/api/metrics/reset`| POST   | Reset all session metrics            |

## How to Run

```bash
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the application
python app.py
```

Open `http://localhost:5000` in a browser. The webcam activates automatically
and the dashboard displays live detections with real-time metrics.

## Precision and Recall Note

Without a ground-truth labeled dataset, true precision and recall cannot be
computed exactly. The system uses a confidence-based proxy where high-confidence
detections are treated as true positives and low-confidence detections as false
positives. This provides a useful approximation for monitoring model behavior
during live inference.
