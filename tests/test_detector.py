from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.detector import Detection, ObjectDetector, _class_color


class TestDetection:
    """Tests for the Detection dataclass."""

    def test_detection_fields(self) -> None:
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.92,
            x1=10,
            y1=20,
            x2=100,
            y2=200,
        )
        assert det.class_name == "person"
        assert det.confidence == 0.92
        assert det.x1 == 10 and det.y2 == 200


class TestObjectDetector:
    """Tests for the ObjectDetector wrapper."""

    @patch("src.detector.YOLO")
    def test_default_confidence_threshold(self, mock_yolo_cls: MagicMock) -> None:
        detector = ObjectDetector()
        assert detector.confidence_threshold == ObjectDetector.DEFAULT_CONFIDENCE_THRESHOLD

    @patch("src.detector.YOLO")
    def test_custom_confidence_threshold(self, mock_yolo_cls: MagicMock) -> None:
        detector = ObjectDetector(confidence_threshold=0.8)
        assert detector.confidence_threshold == 0.8

    @patch("src.detector.YOLO")
    def test_set_confidence_threshold_clamped(self, mock_yolo_cls: MagicMock) -> None:
        detector = ObjectDetector()
        detector.confidence_threshold = 1.5
        assert detector.confidence_threshold == 1.0
        detector.confidence_threshold = -0.3
        assert detector.confidence_threshold == 0.0

    @patch("src.detector.YOLO")
    def test_detect_returns_list(self, mock_yolo_cls: MagicMock) -> None:
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model
        mock_model.names = {0: "person"}

        mock_box = MagicMock()
        mock_box.xyxy = [MagicMock()]
        mock_box.xyxy[0].cpu.return_value.numpy.return_value.astype.return_value = np.array(
            [10, 20, 100, 200]
        )
        mock_box.cls = [MagicMock()]
        mock_box.cls[0].item.return_value = 0
        mock_box.conf = [MagicMock()]
        mock_box.conf[0].item.return_value = 0.95

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model.return_value = [mock_result]

        detector = ObjectDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        assert len(detections) == 1
        assert detections[0].class_name == "person"
        assert detections[0].confidence == 0.95

    @patch("src.detector.YOLO")
    def test_detect_empty_when_no_boxes(self, mock_yolo_cls: MagicMock) -> None:
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model.return_value = [mock_result]

        detector = ObjectDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        assert detections == []

    def test_draw_detections_returns_copy(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            x1=10,
            y1=20,
            x2=100,
            y2=200,
        )
        annotated = ObjectDetector.draw_detections(frame, [det])
        assert annotated is not frame
        assert annotated.shape == frame.shape


class TestClassColor:
    """Tests for the deterministic color generator."""

    def test_returns_tuple_of_three_ints(self) -> None:
        color = _class_color(0)
        assert isinstance(color, tuple)
        assert len(color) == 3
        assert all(isinstance(c, int) for c in color)

    def test_deterministic(self) -> None:
        assert _class_color(5) == _class_color(5)

    def test_different_ids_different_colors(self) -> None:
        assert _class_color(0) != _class_color(1)
