import csv
import io
import json
import os
from datetime import datetime
from typing import Any

from src.metrics import MetricsTracker


class ReportGenerator:
    """Generates performance reports from accumulated detection metrics.

    Supports JSON and CSV export formats. Reports include session summary,
    per-class statistics, precision/recall, and a timeline of frame-level
    metrics.
    """

    OUTPUT_DIR = "reports"

    def __init__(self, metrics_tracker: MetricsTracker) -> None:
        """Initialize the report generator.

        Args:
            metrics_tracker: The MetricsTracker instance holding session data.
        """
        self._tracker = metrics_tracker

    def _build_report_data(self) -> dict[str, Any]:
        """Build the full report payload from current metrics.

        Returns:
            Dictionary with session summary, per-class stats, and timeline.
        """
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
        """Generate the report as a JSON string.

        Args:
            save_to_disk: Whether to also persist the report to the reports/ folder.

        Returns:
            The JSON string of the report.
        """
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
        """Generate the report as a CSV string (timeline rows).

        Args:
            save_to_disk: Whether to also persist the report to the reports/ folder.

        Returns:
            The CSV string of the timeline data.
        """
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
