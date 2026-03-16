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
