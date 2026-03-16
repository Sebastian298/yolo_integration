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
    """Wrapper around the YOLO model for real-time object detection.

    Loads a pre-trained YOLOv8n model and provides a simple interface
    to run inference on individual frames, returning structured detection
    results.
    """

    DEFAULT_CONFIDENCE_THRESHOLD = 0.5
    DEFAULT_MODEL_NAME = "yolov8n.pt"

    def __init__(
        self,
        model_name: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        """Initialize the detector with a YOLO model.

        Args:
            model_name: Name or path of the YOLO model weights.
            confidence_threshold: Minimum confidence to accept a detection.
        """
        self._model_name = model_name or self.DEFAULT_MODEL_NAME
        self._confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.DEFAULT_CONFIDENCE_THRESHOLD
        )
        self._model = YOLO(self._model_name)

    @property
    def confidence_threshold(self) -> float:
        """Return the current confidence threshold."""
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        """Set a new confidence threshold (clamped to 0.0-1.0)."""
        self._confidence_threshold = max(0.0, min(1.0, value))

    @property
    def class_names(self) -> dict[int, str]:
        """Return the mapping of class IDs to human-readable names."""
        return self._model.names  # type: ignore[return-value]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run object detection on a single frame.

        Args:
            frame: BGR image as a NumPy array (OpenCV format).

        Returns:
            List of Detection objects for every object that exceeds the
            confidence threshold.
        """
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
        """Draw bounding boxes and labels on a frame.

        Args:
            frame: Original BGR image.
            detections: List of Detection objects to render.

        Returns:
            A copy of the frame with annotations drawn.
        """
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
    """Generate a deterministic BGR color for a given class ID."""
    rng = np.random.default_rng(seed=class_id * 17 + 42)
    return tuple(int(c) for c in rng.integers(80, 230, size=3))  # type: ignore[return-value]
