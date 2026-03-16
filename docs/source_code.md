# Codigo Fuente del Proyecto

Este documento integra todo el codigo fuente del proyecto con indicacion de carpetas y archivos.

---

## Estructura de Carpetas

```
yolo_integration/
├── app.py
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── video_stream.py
│   ├── metrics.py
│   ├── recorder.py
│   └── report.py
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── templates/
│   └── index.html
├── tests/
│   ├── __init__.py
│   ├── test_detector.py
│   ├── test_metrics.py
│   └── test_report.py
├── recordings/          (generado en runtime)
├── reports/             (generado en runtime)
└── docs/
    ├── assignment.md
    ├── assignment_map.md
    ├── source_code.md
    └── feature/
        └── yolo_detection_system.md
```

---

## Raiz del Proyecto

### `app.py`

```python
from flask import Flask, Response, jsonify, render_template, request

from src.detector import ObjectDetector
from src.metrics import MetricsTracker
from src.recorder import VideoRecorder
from src.report import ReportGenerator
from src.video_stream import VideoStream

app = Flask(__name__)

detector = ObjectDetector()
metrics_tracker = MetricsTracker()
recorder = VideoRecorder()
video_stream = VideoStream(detector, metrics_tracker, recorder)
report_generator = ReportGenerator(metrics_tracker)


@app.route("/")
def index() -> str:
    """Serve the main detection dashboard page."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed() -> Response:
    """Stream MJPEG video with real-time object detections."""
    return Response(
        video_stream.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/metrics")
def api_metrics() -> Response:
    """Return current session metrics as JSON."""
    return jsonify(metrics_tracker.to_dict())


@app.route("/api/record/start", methods=["POST"])
def api_record_start() -> tuple[Response, int]:
    """Start recording the annotated video stream."""
    if recorder.is_recording:
        return jsonify({"status": "already_recording", "path": recorder.current_path}), 200

    try:
        w, h = video_stream.frame_size
        path = recorder.start(w, h)
        return jsonify({"status": "recording_started", "path": path}), 200
    except RuntimeError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/record/stop", methods=["POST"])
def api_record_stop() -> tuple[Response, int]:
    """Stop the current recording."""
    path = recorder.stop()
    if path is None:
        return jsonify({"status": "not_recording"}), 200
    return jsonify({"status": "recording_stopped", "path": path}), 200


@app.route("/api/report")
def api_report() -> Response:
    """Generate and return a JSON performance report."""
    json_str = report_generator.generate_json(save_to_disk=True)
    return Response(json_str, mimetype="application/json")


@app.route("/api/report/csv")
def api_report_csv() -> Response:
    """Generate and return a CSV performance report."""
    csv_str = report_generator.generate_csv(save_to_disk=True)
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=report.csv"},
    )


@app.route("/api/config", methods=["POST"])
def api_config() -> tuple[Response, int]:
    """Update detection configuration (confidence threshold)."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"status": "error", "message": "Invalid JSON body"}), 400

    if "confidence_threshold" in data:
        try:
            value = float(data["confidence_threshold"])
            detector.confidence_threshold = value
            return jsonify({
                "status": "updated",
                "confidence_threshold": detector.confidence_threshold,
            }), 200
        except (ValueError, TypeError):
            return jsonify({"status": "error", "message": "Invalid threshold value"}), 400

    return jsonify({"status": "error", "message": "No recognized config keys"}), 400


@app.route("/api/metrics/reset", methods=["POST"])
def api_metrics_reset() -> tuple[Response, int]:
    """Reset all session metrics."""
    metrics_tracker.reset()
    return jsonify({"status": "metrics_reset"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
```

### `requirements.txt`

```
flask
ultralytics
opencv-python
numpy
pytest
```

### `.gitignore`

```
.venv/
__pycache__/
*.pyc
*.pyo
recordings/
reports/
*.pt
.cursor/
```

---

## `src/`

### `src/__init__.py`

```python

```

### `src/detector.py`

```python
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    """Represents a single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class ObjectDetector:
    """Wrapper around the YOLO model for real-time object detection."""

    DEFAULT_CONFIDENCE_THRESHOLD = 0.5
    DEFAULT_MODEL_NAME = "yolov8n.pt"

    def __init__(
        self,
        model_name: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL_NAME
        self._confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.DEFAULT_CONFIDENCE_THRESHOLD
        )
        self._model = YOLO(self._model_name)

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        self._confidence_threshold = max(0.0, min(1.0, value))

    @property
    def class_names(self) -> dict[int, str]:
        return self._model.names  # type: ignore[return-value]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self._model(
            frame,
            conf=self._confidence_threshold,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                coords = box.xyxy[0].cpu().numpy().astype(int)
                class_id = int(box.cls[0].item())
                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=self._model.names[class_id],
                        confidence=float(box.conf[0].item()),
                        x1=int(coords[0]),
                        y1=int(coords[1]),
                        x2=int(coords[2]),
                        y2=int(coords[3]),
                    )
                )
        return detections

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        detections: list[Detection],
    ) -> np.ndarray:
        annotated = frame.copy()
        for det in detections:
            color = _class_color(det.class_id)
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, 2)
            label = f"{det.class_name} {det.confidence:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated,
                (det.x1, det.y1 - th - baseline - 4),
                (det.x1 + tw, det.y1),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label,
                (det.x1, det.y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return annotated


def _class_color(class_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(seed=class_id * 17 + 42)
    return tuple(int(c) for c in rng.integers(80, 230, size=3))  # type: ignore[return-value]
```

### `src/video_stream.py`

```python
import threading
from typing import Generator, Optional

import cv2
import numpy as np

from src.detector import ObjectDetector
from src.metrics import MetricsTracker
from src.recorder import VideoRecorder


class VideoStream:
    """Manages webcam capture, YOLO inference, and MJPEG streaming."""

    def __init__(
        self,
        detector: ObjectDetector,
        metrics_tracker: MetricsTracker,
        recorder: VideoRecorder,
        camera_index: int = 0,
    ) -> None:
        self._detector = detector
        self._metrics = metrics_tracker
        self._recorder = recorder
        self._camera_index = camera_index
        self._capture: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None

    def _ensure_capture(self) -> cv2.VideoCapture:
        if self._capture is None or not self._capture.isOpened():
            self._capture = cv2.VideoCapture(self._camera_index)
            if not self._capture.isOpened():
                raise RuntimeError(
                    f"Cannot open webcam at index {self._camera_index}"
                )
        return self._capture

    def generate_frames(self) -> Generator[bytes, None, None]:
        cap = self._ensure_capture()
        while True:
            success, frame = cap.read()
            if not success:
                break
            detections = self._detector.detect(frame)
            self._metrics.update(detections)
            annotated = ObjectDetector.draw_detections(frame, detections)
            self._recorder.write_frame(annotated)
            with self._lock:
                self._latest_frame = annotated
            _, buffer = cv2.imencode(".jpg", annotated)
            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

    @property
    def frame_size(self) -> tuple[int, int]:
        cap = self._ensure_capture()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._recorder.stop()
```

### `src/metrics.py`

```python
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from src.detector import Detection


@dataclass
class FrameMetrics:
    timestamp: float
    detection_count: int
    classes: dict[str, int]
    avg_confidence: float


@dataclass
class SessionMetrics:
    total_frames: int = 0
    total_detections: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    detections_per_class: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    confidence_per_class: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    fps: float = 0.0
    start_time: float = field(default_factory=time.time)

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


class MetricsTracker:
    HIGH_CONFIDENCE_THRESHOLD = 0.65

    def __init__(self) -> None:
        self._session = SessionMetrics()
        self._lock = threading.Lock()
        self._prev_detection_count: Optional[int] = None
        self._frame_times: list[float] = []
        self._history: list[FrameMetrics] = []

    @property
    def session(self) -> SessionMetrics:
        return self._session

    @property
    def history(self) -> list[FrameMetrics]:
        return list(self._history)

    def update(self, detections: list[Detection]) -> FrameMetrics:
        now = time.time()
        with self._lock:
            self._session.total_frames += 1
            self._session.total_detections += len(detections)
            classes: dict[str, int] = defaultdict(int)
            total_conf = 0.0
            for det in detections:
                classes[det.class_name] += 1
                self._session.detections_per_class[det.class_name] += 1
                self._session.confidence_per_class[det.class_name].append(det.confidence)
                total_conf += det.confidence
                if det.confidence >= self.HIGH_CONFIDENCE_THRESHOLD:
                    self._session.true_positives += 1
                else:
                    self._session.false_positives += 1
            if self._prev_detection_count is not None:
                drop = self._prev_detection_count - len(detections)
                if drop > 0:
                    self._session.false_negatives += drop
            self._prev_detection_count = len(detections)
            self._frame_times.append(now)
            self._frame_times = [t for t in self._frame_times if now - t <= 2.0]
            if len(self._frame_times) >= 2:
                elapsed = self._frame_times[-1] - self._frame_times[0]
                self._session.fps = (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0
            avg_conf = total_conf / len(detections) if detections else 0.0
            frame_metrics = FrameMetrics(
                timestamp=now,
                detection_count=len(detections),
                classes=dict(classes),
                avg_confidence=avg_conf,
            )
            self._history.append(frame_metrics)
            return frame_metrics

    def reset(self) -> None:
        with self._lock:
            self._session = SessionMetrics()
            self._prev_detection_count = None
            self._frame_times.clear()
            self._history.clear()

    def to_dict(self) -> dict:
        with self._lock:
            s = self._session
            avg_conf_per_class = {}
            for cls, confs in s.confidence_per_class.items():
                avg_conf_per_class[cls] = sum(confs) / len(confs) if confs else 0.0
            return {
                "total_frames": s.total_frames,
                "total_detections": s.total_detections,
                "fps": round(s.fps, 1),
                "precision": round(s.precision, 4),
                "recall": round(s.recall, 4),
                "f1_score": round(s.f1_score, 4),
                "true_positives": s.true_positives,
                "false_positives": s.false_positives,
                "false_negatives": s.false_negatives,
                "detections_per_class": dict(s.detections_per_class),
                "avg_confidence_per_class": {k: round(v, 4) for k, v in avg_conf_per_class.items()},
                "session_duration_s": round(time.time() - s.start_time, 1),
            }
```

### `src/recorder.py`

```python
import os
import threading
from datetime import datetime
from typing import Optional

import cv2
import numpy as np


class VideoRecorder:
    OUTPUT_DIR = "recordings"
    CODEC = "mp4v"
    DEFAULT_FPS = 20.0

    def __init__(self) -> None:
        self._writer: Optional[cv2.VideoWriter] = None
        self._lock = threading.Lock()
        self._recording = False
        self._current_path: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def current_path(self) -> Optional[str]:
        return self._current_path

    def start(self, frame_width: int, frame_height: int) -> str:
        with self._lock:
            if self._recording:
                return self._current_path or ""
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detection_{timestamp}.mp4"
            filepath = os.path.join(self.OUTPUT_DIR, filename)
            fourcc = cv2.VideoWriter_fourcc(*self.CODEC)
            self._writer = cv2.VideoWriter(
                filepath, fourcc, self.DEFAULT_FPS, (frame_width, frame_height)
            )
            self._recording = True
            self._current_path = filepath
            return filepath

    def write_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._recording and self._writer is not None:
                self._writer.write(frame)

    def stop(self) -> Optional[str]:
        with self._lock:
            if not self._recording or self._writer is None:
                return None
            self._writer.release()
            self._writer = None
            self._recording = False
            path = self._current_path
            self._current_path = None
            return path
```

### `src/report.py`

```python
import csv
import io
import json
import os
from datetime import datetime
from typing import Any

from src.metrics import MetricsTracker


class ReportGenerator:
    OUTPUT_DIR = "reports"

    def __init__(self, metrics_tracker: MetricsTracker) -> None:
        self._tracker = metrics_tracker

    def _build_report_data(self) -> dict[str, Any]:
        summary = self._tracker.to_dict()
        history = self._tracker.history
        timeline = [
            {
                "frame": i + 1,
                "timestamp": round(fm.timestamp, 3),
                "detections": fm.detection_count,
                "classes": fm.classes,
                "avg_confidence": round(fm.avg_confidence, 4),
            }
            for i, fm in enumerate(history)
        ]
        return {
            "generated_at": datetime.now().isoformat(),
            "summary": summary,
            "timeline": timeline,
        }

    def generate_json(self, save_to_disk: bool = True) -> str:
        data = self._build_report_data()
        json_str = json.dumps(data, indent=2, ensure_ascii=False)
        if save_to_disk:
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.OUTPUT_DIR, f"report_{timestamp}.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json_str)
        return json_str

    def generate_csv(self, save_to_disk: bool = True) -> str:
        data = self._build_report_data()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["frame", "timestamp", "detections", "classes", "avg_confidence"])
        for row in data["timeline"]:
            writer.writerow([
                row["frame"],
                row["timestamp"],
                row["detections"],
                json.dumps(row["classes"]),
                row["avg_confidence"],
            ])
        csv_str = output.getvalue()
        if save_to_disk:
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.OUTPUT_DIR, f"report_{timestamp}.csv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(csv_str)
        return csv_str
```

---

## `static/`

### `static/css/style.css`

```css
*, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

:root {
    --bg-primary: #0f1117;
    --bg-secondary: #1a1d27;
    --bg-card: #222636;
    --text-primary: #e4e6f0;
    --text-secondary: #9498ad;
    --accent: #6366f1;
    --accent-hover: #818cf8;
    --success: #22c55e;
    --danger: #ef4444;
    --warning: #f59e0b;
    --border: #2e3348;
    --radius: 10px;
}

body {
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
}

header {
    text-align: center;
    padding: 1.5rem 1rem 1rem;
    border-bottom: 1px solid var(--border);
}

header h1 { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; }
.subtitle { color: var(--text-secondary); font-size: 0.9rem; margin-top: 0.25rem; }

main {
    flex: 1;
    padding: 1.25rem;
    max-width: 1440px;
    margin: 0 auto;
    width: 100%;
}

.layout {
    display: grid;
    grid-template-columns: 1fr 320px;
    gap: 1.25rem;
    align-items: start;
}

.video-section { display: flex; flex-direction: column; gap: 1rem; }

.video-container {
    position: relative;
    background: #000;
    border-radius: var(--radius);
    overflow: hidden;
    border: 1px solid var(--border);
}

.video-container img { display: block; width: 100%; height: auto; }

.fps-overlay {
    position: absolute;
    top: 12px;
    left: 12px;
    background: rgba(0, 0, 0, 0.7);
    color: var(--success);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

.controls {
    background: var(--bg-secondary);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.control-group label {
    display: block;
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin-bottom: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
}

.slider-row { display: flex; align-items: center; gap: 0.75rem; }
.slider-row input[type="range"] { flex: 1; accent-color: var(--accent); height: 6px; }
.slider-row span { font-variant-numeric: tabular-nums; font-weight: 600; min-width: 3ch; text-align: right; }

.buttons { display: flex; flex-wrap: wrap; gap: 0.5rem; }

.btn {
    padding: 0.55rem 1.1rem;
    border: none;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, transform 0.1s;
}

.btn:active { transform: scale(0.97); }
.btn-record { background: var(--success); color: #fff; }
.btn-record.recording { background: var(--danger); }
.btn-report { background: var(--accent); color: #fff; }
.btn-report:hover { background: var(--accent-hover); }
.btn-report-csv { background: var(--warning); color: #1a1d27; }
.btn-reset { background: var(--bg-card); color: var(--text-secondary); border: 1px solid var(--border); }
.btn-reset:hover { color: var(--text-primary); border-color: var(--text-secondary); }

.metrics-panel {
    background: var(--bg-secondary);
    border-radius: var(--radius);
    padding: 1.25rem;
    border: 1px solid var(--border);
    position: sticky;
    top: 1rem;
    max-height: calc(100vh - 2rem);
    overflow-y: auto;
}

.metrics-panel h2 { font-size: 1.1rem; margin-bottom: 0.75rem; }
.metrics-panel h3 {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin-top: 1rem;
    margin-bottom: 0.5rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.metric-card {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0.65rem;
    background: var(--bg-card);
    border-radius: 8px;
    margin-bottom: 0.4rem;
}

.metric-card.highlight { border-left: 3px solid var(--accent); }
.metric-label { font-size: 0.8rem; color: var(--text-secondary); }
.metric-value { font-size: 0.95rem; font-weight: 700; font-variant-numeric: tabular-nums; }

.class-breakdown { display: flex; flex-direction: column; gap: 0.35rem; }

.class-badge {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.4rem 0.65rem;
    background: var(--bg-card);
    border-radius: 8px;
    font-size: 0.82rem;
}

.class-badge .class-name { font-weight: 600; }
.class-badge .class-count {
    background: var(--accent);
    color: #fff;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 700;
}

.placeholder { color: var(--text-secondary); font-size: 0.82rem; font-style: italic; }

footer {
    text-align: center;
    padding: 1rem;
    color: var(--text-secondary);
    font-size: 0.78rem;
    border-top: 1px solid var(--border);
}

@media (max-width: 900px) {
    .layout { grid-template-columns: 1fr; }
    .metrics-panel { position: static; max-height: none; }
}
```

### `static/js/app.js`

```javascript
document.addEventListener("DOMContentLoaded", () => {
    const METRICS_INTERVAL_MS = 1000;

    const elements = {
        fps: document.getElementById("metricFps"),
        fpsOverlay: document.getElementById("fpsOverlay"),
        frames: document.getElementById("metricFrames"),
        detections: document.getElementById("metricDetections"),
        duration: document.getElementById("metricDuration"),
        precision: document.getElementById("metricPrecision"),
        recall: document.getElementById("metricRecall"),
        f1: document.getElementById("metricF1"),
        tp: document.getElementById("metricTP"),
        fp: document.getElementById("metricFP"),
        fn: document.getElementById("metricFN"),
        classBreakdown: document.getElementById("classBreakdown"),
        confidenceSlider: document.getElementById("confidenceSlider"),
        confidenceValue: document.getElementById("confidenceValue"),
        btnRecord: document.getElementById("btnRecord"),
        btnReport: document.getElementById("btnReport"),
        btnReportCsv: document.getElementById("btnReportCsv"),
        btnReset: document.getElementById("btnReset"),
    };

    let isRecording = false;

    function formatDuration(seconds) {
        const m = Math.floor(seconds / 60);
        const s = Math.floor(seconds % 60);
        return `${m}m ${s}s`;
    }

    async function fetchMetrics() {
        try {
            const response = await fetch("/api/metrics");
            if (!response.ok) return;
            const data = await response.json();
            elements.fps.textContent = data.fps;
            elements.fpsOverlay.textContent = `${data.fps} FPS`;
            elements.frames.textContent = data.total_frames.toLocaleString();
            elements.detections.textContent = data.total_detections.toLocaleString();
            elements.duration.textContent = formatDuration(data.session_duration_s);
            elements.precision.textContent = (data.precision * 100).toFixed(1) + "%";
            elements.recall.textContent = (data.recall * 100).toFixed(1) + "%";
            elements.f1.textContent = (data.f1_score * 100).toFixed(1) + "%";
            elements.tp.textContent = data.true_positives.toLocaleString();
            elements.fp.textContent = data.false_positives.toLocaleString();
            elements.fn.textContent = data.false_negatives.toLocaleString();
            renderClassBreakdown(data.detections_per_class, data.avg_confidence_per_class);
        } catch {}
    }

    function renderClassBreakdown(perClass, avgConf) {
        const entries = Object.entries(perClass).sort((a, b) => b[1] - a[1]);
        if (entries.length === 0) {
            elements.classBreakdown.innerHTML = '<p class="placeholder">Waiting for detections...</p>';
            return;
        }
        elements.classBreakdown.innerHTML = entries
            .map(([cls, count]) => {
                const conf = avgConf[cls] ? (avgConf[cls] * 100).toFixed(1) + "%" : "--";
                return `<div class="class-badge">
                    <span class="class-name">${cls}</span>
                    <span title="Avg confidence: ${conf}"><span class="class-count">${count.toLocaleString()}</span></span>
                </div>`;
            })
            .join("");
    }

    elements.confidenceSlider.addEventListener("input", (e) => {
        elements.confidenceValue.textContent = parseFloat(e.target.value).toFixed(2);
    });

    elements.confidenceSlider.addEventListener("change", async (e) => {
        await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ confidence_threshold: parseFloat(e.target.value) }),
        });
    });

    elements.btnRecord.addEventListener("click", async () => {
        if (isRecording) {
            const res = await fetch("/api/record/stop", { method: "POST" });
            const data = await res.json();
            if (data.status === "recording_stopped" || data.status === "not_recording") {
                isRecording = false;
                elements.btnRecord.textContent = "Start Recording";
                elements.btnRecord.classList.remove("recording");
            }
        } else {
            const res = await fetch("/api/record/start", { method: "POST" });
            const data = await res.json();
            if (data.status === "recording_started" || data.status === "already_recording") {
                isRecording = true;
                elements.btnRecord.textContent = "Stop Recording";
                elements.btnRecord.classList.add("recording");
            }
        }
    });

    elements.btnReport.addEventListener("click", () => window.open("/api/report", "_blank"));
    elements.btnReportCsv.addEventListener("click", () => window.open("/api/report/csv", "_blank"));
    elements.btnReset.addEventListener("click", async () => {
        await fetch("/api/metrics/reset", { method: "POST" });
    });

    setInterval(fetchMetrics, METRICS_INTERVAL_MS);
    fetchMetrics();
});
```

---

## `templates/`

### `templates/index.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>YOLO Real-Time Detection</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <header>
        <h1>YOLO Real-Time Object Detection</h1>
        <p class="subtitle">Live webcam detection with performance analytics</p>
    </header>

    <main>
        <div class="layout">
            <section class="video-section">
                <div class="video-container">
                    <img id="videoFeed" src="{{ url_for('video_feed') }}" alt="Live Detection Feed">
                    <div id="fpsOverlay" class="fps-overlay">-- FPS</div>
                </div>

                <div class="controls">
                    <div class="control-group">
                        <label for="confidenceSlider">Confidence Threshold</label>
                        <div class="slider-row">
                            <input type="range" id="confidenceSlider" min="0.1" max="0.95" step="0.05" value="0.5">
                            <span id="confidenceValue">0.50</span>
                        </div>
                    </div>
                    <div class="control-group buttons">
                        <button id="btnRecord" class="btn btn-record">Start Recording</button>
                        <button id="btnReport" class="btn btn-report">Download Report (JSON)</button>
                        <button id="btnReportCsv" class="btn btn-report-csv">Download Report (CSV)</button>
                        <button id="btnReset" class="btn btn-reset">Reset Metrics</button>
                    </div>
                </div>
            </section>

            <aside class="metrics-panel">
                <h2>Live Metrics</h2>
                <div class="metric-card"><span class="metric-label">FPS</span><span id="metricFps" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">Total Frames</span><span id="metricFrames" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">Total Detections</span><span id="metricDetections" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">Session Duration</span><span id="metricDuration" class="metric-value">--</span></div>
                <h3>Performance</h3>
                <div class="metric-card highlight"><span class="metric-label">Precision</span><span id="metricPrecision" class="metric-value">--</span></div>
                <div class="metric-card highlight"><span class="metric-label">Recall</span><span id="metricRecall" class="metric-value">--</span></div>
                <div class="metric-card highlight"><span class="metric-label">F1 Score</span><span id="metricF1" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">True Positives</span><span id="metricTP" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">False Positives</span><span id="metricFP" class="metric-value">--</span></div>
                <div class="metric-card"><span class="metric-label">False Negatives</span><span id="metricFN" class="metric-value">--</span></div>
                <h3>Detections by Class</h3>
                <div id="classBreakdown" class="class-breakdown">
                    <p class="placeholder">Waiting for detections...</p>
                </div>
            </aside>
        </div>
    </main>

    <footer>
        <p>YOLO Integration &mdash; Real-Time Object Detection System</p>
    </footer>

    <script src="{{ url_for('static', filename='js/app.js') }}"></script>
</body>
</html>
```

---

## `tests/`

Los archivos de tests (`test_detector.py`, `test_metrics.py`, `test_report.py`) contienen pruebas unitarias con pytest. Ver archivos en `tests/` para el codigo completo.
