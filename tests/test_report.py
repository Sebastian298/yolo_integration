import json

import pytest

from src.detector import Detection
from src.metrics import MetricsTracker
from src.report import ReportGenerator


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


class TestReportGenerator:
    """Tests for the ReportGenerator JSON and CSV output."""

    def _create_populated_generator(self) -> ReportGenerator:
        """Create a ReportGenerator with some detection data already tracked."""
        tracker = MetricsTracker()
        tracker.update([_make_detection(), _make_detection(class_name="car", class_id=1)])
        tracker.update([_make_detection(confidence=0.7)])
        return ReportGenerator(tracker)

    def test_json_report_is_valid_json(self) -> None:
        gen = self._create_populated_generator()
        json_str = gen.generate_json(save_to_disk=False)
        data = json.loads(json_str)
        assert "summary" in data
        assert "timeline" in data
        assert "generated_at" in data

    def test_json_report_summary_fields(self) -> None:
        gen = self._create_populated_generator()
        data = json.loads(gen.generate_json(save_to_disk=False))
        summary = data["summary"]
        assert summary["total_frames"] == 2
        assert summary["total_detections"] == 3

    def test_json_report_timeline_length(self) -> None:
        gen = self._create_populated_generator()
        data = json.loads(gen.generate_json(save_to_disk=False))
        assert len(data["timeline"]) == 2

    def test_csv_report_has_header_and_rows(self) -> None:
        gen = self._create_populated_generator()
        csv_str = gen.generate_csv(save_to_disk=False)
        lines = csv_str.strip().splitlines()
        assert lines[0].strip() == "frame,timestamp,detections,classes,avg_confidence"
        assert len(lines) == 3  # header + 2 data rows

    def test_csv_row_values(self) -> None:
        gen = self._create_populated_generator()
        csv_str = gen.generate_csv(save_to_disk=False)
        lines = csv_str.strip().split("\n")
        first_row = lines[1].split(",", 3)
        assert first_row[0] == "1"
        assert int(first_row[2]) == 2

    def test_json_report_saves_to_disk(self, tmp_path: pytest.TempPathFactory) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection()])
        gen = ReportGenerator(tracker)
        gen.OUTPUT_DIR = str(tmp_path)
        gen.generate_json(save_to_disk=True)

        import os
        files = os.listdir(str(tmp_path))
        json_files = [f for f in files if f.endswith(".json")]
        assert len(json_files) == 1

    def test_csv_report_saves_to_disk(self, tmp_path: pytest.TempPathFactory) -> None:
        tracker = MetricsTracker()
        tracker.update([_make_detection()])
        gen = ReportGenerator(tracker)
        gen.OUTPUT_DIR = str(tmp_path)
        gen.generate_csv(save_to_disk=True)

        import os
        files = os.listdir(str(tmp_path))
        csv_files = [f for f in files if f.endswith(".csv")]
        assert len(csv_files) == 1
