import os
import threading
from datetime import datetime
from typing import Optional

import cv2
import numpy as np


class VideoRecorder:
    """Records annotated video frames to disk using OpenCV VideoWriter.

    Thread-safe start/stop interface so the Flask request handlers can
    toggle recording while the streaming loop keeps writing frames.
    """

    OUTPUT_DIR = "recordings"
    CODEC = "mp4v"
    DEFAULT_FPS = 20.0

    def __init__(self) -> None:
        """Initialize the recorder in a stopped state."""
        self._writer: Optional[cv2.VideoWriter] = None
        self._lock = threading.Lock()
        self._recording = False
        self._current_path: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        """Return whether the recorder is currently active."""
        return self._recording

    @property
    def current_path(self) -> Optional[str]:
        """Return the file path of the active recording, if any."""
        return self._current_path

    def start(self, frame_width: int, frame_height: int) -> str:
        """Begin recording to a new timestamped video file.

        Args:
            frame_width: Width of the video frames.
            frame_height: Height of the video frames.

        Returns:
            The file path of the new recording.
        """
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
        """Write a single frame if recording is active.

        Args:
            frame: BGR image as a NumPy array.
        """
        with self._lock:
            if self._recording and self._writer is not None:
                self._writer.write(frame)

    def stop(self) -> Optional[str]:
        """Stop the current recording and release the writer.

        Returns:
            The file path of the completed recording, or None if not recording.
        """
        with self._lock:
            if not self._recording or self._writer is None:
                return None
            self._writer.release()
            self._writer = None
            self._recording = False
            path = self._current_path
            self._current_path = None
            return path
