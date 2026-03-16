import threading
from typing import Generator, Optional

import cv2
import numpy as np

from src.detector import ObjectDetector
from src.metrics import MetricsTracker
from src.recorder import VideoRecorder


class VideoStream:
    """Manages webcam capture, YOLO inference, and MJPEG streaming.

    Orchestrates the detector, metrics tracker, and recorder to produce
    an annotated video stream consumable by Flask's streaming response.
    """

    def __init__(
        self,
        detector: ObjectDetector,
        metrics_tracker: MetricsTracker,
        recorder: VideoRecorder,
        camera_index: int = 0,
    ) -> None:
        """Initialize the video stream pipeline.

        Args:
            detector: ObjectDetector instance for running YOLO inference.
            metrics_tracker: MetricsTracker to record per-frame statistics.
            recorder: VideoRecorder for optional video recording.
            camera_index: Index of the webcam device (0 = default).
        """
        self._detector = detector
        self._metrics = metrics_tracker
        self._recorder = recorder
        self._camera_index = camera_index
        self._capture: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None

    def _ensure_capture(self) -> cv2.VideoCapture:
        """Open the webcam if not already open.

        Returns:
            The active VideoCapture instance.

        Raises:
            RuntimeError: If the webcam cannot be opened.
        """
        if self._capture is None or not self._capture.isOpened():
            self._capture = cv2.VideoCapture(self._camera_index)
            if not self._capture.isOpened():
                raise RuntimeError(
                    f"Cannot open webcam at index {self._camera_index}"
                )
        return self._capture

    def generate_frames(self) -> Generator[bytes, None, None]:
        """Yield MJPEG frames for Flask's streaming response.

        Each iteration captures a frame, runs detection, annotates the
        image, updates metrics, optionally records, and encodes to JPEG.

        Yields:
            MJPEG-formatted byte chunks suitable for multipart/x-mixed-replace.
        """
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
        """Return (width, height) of the current capture device.

        Returns:
            Tuple of (width, height) in pixels.
        """
        cap = self._ensure_capture()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def release(self) -> None:
        """Release the webcam and stop recording if active."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._recorder.stop()
