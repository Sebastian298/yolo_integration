import pytest

from src.detector import Detection
from src.metrics import MetricsTracker, SessionMetrics


def _make_detection(
    class_name: str = "person",
    confidence: float = 0.9,
    class_id: int = 0,
) -> Detection:
    """Helper to create a Detection with sensible defaults."""
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        x1=0,
        y1=0,
        x2=100,
        y2=100,
    )


class TestSessionMetrics:
    """Tests for the SessionMetrics dataclass properties."""

    def test_precision_no_detections(self) -> None:
        s = SessionMetrics()
        assert s.precision == 0.0

    def test_recall_no_detections(self) -> None:
        s = SessionMetrics()
        assert s.recall == 0.0

    def test_precision_calculation(self) -> None:
        s = SessionMetrics(true_positives=8, false_positives=2)
        assert s.precision == pytest.approx(0.8)

    def test_recall_calculation(self) -> None:
        s = SessionMetrics(true_positives=8, false_negatives=2)
        assert s.recall == pytest.approx(0.8)

    def test_f1_score(self) -> None:
        s = SessionMetrics(true_positives=8, false_positives=2, false_negatives=2)
        expected = 2 * 0.8 * 0.8 / (0.8 + 0.8)
        assert s.f1_score == pytest.approx(expected)


class TestMetricsTracker:
    """Tests for the MetricsTracker update and aggregation logic."""

    def test_update_increments_frames(self) -> None:
        tracker = MetricsTracker()
        tracker.update([])
        tracker.update([])
        assert tracker.session.total_frames == 2

    def test_update_counts_detections(self) -> None:
        tracker = MetricsTracker()
        dets = [_make_detection(), _make_detection(class_name="car", class_id=1)]
        tracker.update(dets)
        assert tracker.session.total_detections == 2

    def test_high_confidence_counted_as_tp(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection(confidence=0.9)])
        assert tracker.session.true_positives == 1
        assert tracker.session.false_positives == 0

    def test_low_confidence_counted_as_fp(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection(confidence=0.3)])
        assert tracker.session.false_positives == 1
        assert tracker.session.true_positives == 0

    def test_false_negatives_on_count_drop(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection(), _make_detection()])
        tracker.update([_make_detection()])
        assert tracker.session.false_negatives == 1

    def test_no_false_negatives_on_count_increase(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection()])
        tracker.update([_make_detection(), _make_detection()])
        assert tracker.session.false_negatives == 0

    def test_detections_per_class(self) -> None:
        tracker = MetricsTracker()
        tracker.update([
            _make_detection(class_name="person"),
            _make_detection(class_name="car", class_id=1),
            _make_detection(class_name="person"),
        ])
        assert tracker.session.detections_per_class["person"] == 2
        assert tracker.session.detections_per_class["car"] == 1

    def test_reset_clears_everything(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection()])
        tracker.reset()
        assert tracker.session.total_frames == 0
        assert tracker.session.total_detections == 0
        assert len(tracker.history) == 0

    def test_to_dict_contains_expected_keys(self) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection()])
        d = tracker.to_dict()
        expected_keys = {
            "total_frames",
            "total_detections",
            "fps",
            "precision",
            "recall",
            "f1_score",
            "true_positives",
            "false_positives",
            "false_negatives",
            "detections_per_class",
            "avg_confidence_per_class",
            "session_duration_s",
        }
        assert expected_keys.issubset(d.keys())

    def test_frame_metrics_returned(self) -> None:
        tracker = MetricsTracker()
        fm = tracker.update([_make_detection(confidence=0.85)])
        assert fm.detection_count == 1
        assert fm.avg_confidence == pytest.approx(0.85)
        assert fm.classes == {"person": 1}
