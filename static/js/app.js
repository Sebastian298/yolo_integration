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
        } catch {
            // Network error — silently retry on next interval
        }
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
                return `
                    <div class="class-badge">
                        <span class="class-name">${cls}</span>
                        <span title="Avg confidence: ${conf}">
                            <span class="class-count">${count.toLocaleString()}</span>
                        </span>
                    </div>`;
            })
            .join("");
    }

    elements.confidenceSlider.addEventListener("input", (e) => {
        const value = parseFloat(e.target.value).toFixed(2);
        elements.confidenceValue.textContent = value;
    });

    elements.confidenceSlider.addEventListener("change", async (e) => {
        const value = parseFloat(e.target.value);
        await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ confidence_threshold: value }),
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

    elements.btnReport.addEventListener("click", () => {
        window.open("/api/report", "_blank");
    });

    elements.btnReportCsv.addEventListener("click", () => {
        window.open("/api/report/csv", "_blank");
    });

    elements.btnReset.addEventListener("click", async () => {
        await fetch("/api/metrics/reset", { method: "POST" });
    });

    setInterval(fetchMetrics, METRICS_INTERVAL_MS);
    fetchMetrics();
});
