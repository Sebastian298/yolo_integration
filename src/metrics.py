import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from src.detector import Detection


@dataclass
class FrameMetrics:
    """Snapshot of metrics for a single processed frame."""

    timestamp: float
    detection_count: int
    classes: dict[str, int]
    avg_confidence: float


@dataclass
class SessionMetrics:
    """Aggregated metrics for the entire detection session."""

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
        """Calculate precision: TP / (TP + FP)."""
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def recall(self) -> float:
        """Calculate recall: TP / (TP + FN)."""
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator > 0 else 0.0

    @property
    def f1_score(self) -> float:
        """Calculate F1 score: harmonic mean of precision and recall."""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


class MetricsTracker:
    """Tracks detection metrics across frames in a thread-safe manner.

    Uses a confidence-based heuristic to estimate TP/FP/FN when no
    ground-truth labels are available:
      - Detections with confidence >= high_threshold are counted as TP.
      - Detections with confidence < high_threshold are counted as FP.
      - A drop in object count between consecutive frames estimates FN.
    """

    HIGH_CONFIDENCE_THRESHOLD = 0.65

    def __init__(self) -> None:
        """Initialize the metrics tracker with empty session data."""
        self._session = SessionMetrics()
        self._lock = threading.Lock()
        self._prev_detection_count: Optional[int] = None
        self._frame_times: list[float] = []
        self._history: list[FrameMetrics] = []

    @property
    def session(self) -> SessionMetrics:
        """Return a reference to the current session metrics."""
        return self._session

    @property
    def history(self) -> list[FrameMetrics]:
        """Return the frame-level metrics history."""
        return list(self._history)

    def update(self, detections: list[Detection]) -> FrameMetrics:
        """Record detections for a new frame and update session metrics.

        Args:
            detections: List of detections produced for the current frame.

        Returns:
            A FrameMetrics snapshot for this frame.
        """
        now = time.time()
        with self._lock:
            self._session.total_frames += 1
            self._session.total_detections += len(detections)

            classes: dict[str, int] = defaultdict(int)
            total_conf = 0.0

            for det in detections:
                classes[det.class_name] += 1
                self._session.detections_per_class[det.class_name] += 1
                self._session.confidence_per_class[det.class_name].append(
                    det.confidence
                )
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
            self._frame_times = [
                t for t in self._frame_times if now - t <= 2.0
            ]
            if len(self._frame_times) >= 2:
                elapsed = self._frame_times[-1] - self._frame_times[0]
                self._session.fps = (
                    (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0
                )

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
        """Reset all session metrics and history."""
        with self._lock:
            self._session = SessionMetrics()
            self._prev_detection_count = None
            self._frame_times.clear()
            self._history.clear()

    def to_dict(self) -> dict:
        """Serialize current metrics to a JSON-compatible dictionary."""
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
                "avg_confidence_per_class": {
                    k: round(v, 4) for k, v in avg_conf_per_class.items()
                },
                "session_duration_s": round(time.time() - s.start_time, 1),
            }
