import math
import os
import platform
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

import database
from encodings_manager import DLIB_LOCK, EncodingsManager


def distance_to_confidence(face_distance: float, threshold: float = 0.55) -> float:
    """
    Convert dlib Euclidean face distance into an intuitive 0-100% confidence score.
    """
    if face_distance > threshold:
        range_val = max(1e-6, 1.0 - threshold)
        linear = max(0.0, (1.0 - face_distance) / range_val)
        return round(linear * 55.0, 1)
    else:
        range_val = max(1e-6, threshold)
        linear = (threshold - face_distance) / range_val
        # Smooth curve mapping threshold -> ~72%, 0.0 -> 99.9%
        score = 72.0 + 27.9 * math.pow(linear, 0.75)
        return round(min(99.9, max(0.0, score)), 1)


def draw_corner_brackets(
    frame: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    bracket_len: int = 22,
) -> None:
    """Draw sleek SaaS-style corner brackets with a subtle thin bounding rectangle."""
    w = max(1, right - left)
    h = max(1, bottom - top)
    bl = min(bracket_len, max(8, w // 4), max(8, h // 4))

    # Subtle translucent-look outer box (thin 1px border)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 1, cv2.LINE_AA)

    # Top-left
    cv2.line(frame, (left, top), (left + bl, top), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (left, top), (left, top + bl), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (right, top), (right - bl, top), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (right, top), (right, top + bl), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (left, bottom), (left + bl, bottom), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (left, bottom), (left, bottom - bl), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (right, bottom), (right - bl, bottom), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (right, bottom), (right, bottom - bl), color, thickness, cv2.LINE_AA)


def draw_label_pill(
    frame: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    label: str,
    sublabel: Optional[str],
    accent_color: Tuple[int, int, int],
) -> None:
    """Draw a high-contrast label pill above (or inside) the bounding box."""
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.52
    thickness = 1

    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad_x = 10
    pad_y = 6
    pill_h = th + pad_y * 2
    pill_w = max(tw + pad_x * 2, min(right - left, 140))

    frame_h, frame_w = frame.shape[:2]
    pill_left = max(4, min(left, frame_w - pill_w - 4))
    pill_top = top - pill_h - 6
    if pill_top < 4:
        pill_top = min(bottom + 6, frame_h - pill_h - 4)
    pill_bottom = pill_top + pill_h
    pill_right = pill_left + pill_w

    # Dark backing pill
    overlay = frame.copy()
    cv2.rectangle(overlay, (pill_left, pill_top), (pill_right, pill_bottom), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)

    # Colored accent bar on left edge
    cv2.rectangle(frame, (pill_left, pill_top), (pill_left + 4, pill_bottom), accent_color, -1)
    cv2.rectangle(frame, (pill_left, pill_top), (pill_right, pill_bottom), accent_color, 1, cv2.LINE_AA)

    text_y = pill_top + pad_y + th - 1
    cv2.putText(
        frame,
        label,
        (pill_left + pad_x + 2, text_y),
        font,
        font_scale,
        (248, 250, 252),
        thickness,
        cv2.LINE_AA,
    )

    if sublabel:
        sub_scale = 0.42
        (sw, sh), _ = cv2.getTextSize(sublabel, font, sub_scale, 1)
        sub_w = sw + 14
        sub_h = sh + 8
        sub_left = max(4, min(left, frame_w - sub_w - 4))
        sub_top = bottom + 6
        if sub_top + sub_h > frame_h - 4:
            sub_top = max(4, bottom - sub_h - 4)
        overlay2 = frame.copy()
        cv2.rectangle(
            overlay2, (sub_left, sub_top), (sub_left + sub_w, sub_top + sub_h), (15, 23, 42), -1
        )
        cv2.addWeighted(overlay2, 0.80, frame, 0.20, 0, frame)
        cv2.putText(
            frame,
            sublabel,
            (sub_left + 7, sub_top + sh + 3),
            font,
            sub_scale,
            accent_color,
            1,
            cv2.LINE_AA,
        )


class FaceAttendanceCamera:
    """
    Manages OpenCV webcam capture, 0.25x-scaled face recognition on a dedicated worker
    thread, smart cooldown attendance logging, and MJPEG frame generation.
    """

    def __init__(
        self,
        encodings_manager: EncodingsManager,
        camera_index: int = 0,
        cooldown_seconds: int = 600,
        tolerance: float = 0.52,
        scale_factor: float = 0.25,
    ) -> None:
        self.encodings_manager = encodings_manager
        self.camera_index = camera_index
        self.cooldown_seconds = cooldown_seconds
        self.tolerance = tolerance
        self.scale_factor = scale_factor

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._paused = False
        self._reconnect_requested = False
        self._camera_online = False
        self._last_error: Optional[str] = None

        self._frame_lock = threading.Lock()
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_annotated_jpeg: Optional[bytes] = None
        self._frame_width = 1280
        self._frame_height = 720

        self._det_lock = threading.Lock()
        self._detections: List[Dict[str, Any]] = []
        self._last_detection_ts: float = 0.0

        self._cooldown_lock = threading.Lock()
        self._last_logged_ts: Dict[str, float] = {}
        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._event_seq = 0

        self._fps = 0.0
        self._rec_fps = 0.0
        self._capture_thread: Optional[threading.Thread] = None
        self._recognition_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start capture and recognition background threads (idempotent)."""
        if self._running:
            return
        self._running = True
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="CameraCaptureThread", daemon=True
        )
        self._recognition_thread = threading.Thread(
            target=self._recognition_loop, name="FaceRecognitionThread", daemon=True
        )
        self._capture_thread.start()
        self._recognition_thread.start()

    def stop(self) -> None:
        """Stop threads and release camera hardware."""
        self._running = False
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        if self._recognition_thread and self._recognition_thread.is_alive():
            self._recognition_thread.join(timeout=2.0)
        self._release_capture()

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def set_cooldown(self, seconds: int) -> None:
        with self._cooldown_lock:
            self.cooldown_seconds = max(0, int(seconds))

    def set_tolerance(self, tolerance: float) -> None:
        self.tolerance = min(0.75, max(0.30, float(tolerance)))

    def reconnect(self) -> None:
        """Request camera reopen safely on the capture thread."""
        self._reconnect_requested = True
        self._camera_online = False

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Attempt to open the webcam using platform-appropriate OpenCV backend."""
        backends = []
        if platform.system() == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            try:
                cap = cv2.VideoCapture(self.camera_index, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return cap
                    cap.release()
                elif cap is not None:
                    cap.release()
            except Exception:
                pass
        return None

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _build_standby_frame(self, title: str, subtitle: str) -> np.ndarray:
        """Generate a sleek fallback frame when camera is unavailable or paused."""
        h, w = 540, 960
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (18, 12, 9)  # Deep obsidian BGR (#090c12)

        # Subtle grid lines
        for x in range(0, w, 48):
            cv2.line(frame, (x, 0), (x, h), (28, 22, 18), 1)
        for y in range(0, h, 48):
            cv2.line(frame, (0, y), (w, y), (28, 22, 18), 1)

        # Center frame card
        cx, cy = w // 2, h // 2
        cv2.rectangle(frame, (cx - 290, cy - 95), (cx + 290, cy + 95), (36, 26, 20), -1)
        cv2.rectangle(frame, (cx - 290, cy - 95), (cx + 290, cy + 95), (90, 72, 55), 1)

        # Status dot
        dot_color = (80, 180, 245) if self._paused else (85, 85, 240)
        cv2.circle(frame, (cx - 245, cy - 45), 7, dot_color, -1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, title, (cx - 225, cy - 38), font, 0.78, (245, 240, 235), 1, cv2.LINE_AA)
        cv2.putText(frame, subtitle, (cx - 245, cy + 8), font, 0.48, (175, 165, 155), 1, cv2.LINE_AA)
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(
            frame,
            f"LOCAL TIME: {ts}   |   CACHE: {self.encodings_manager.count()} FACES",
            (cx - 245, cy + 54),
            font,
            0.44,
            (130, 195, 145),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _capture_loop(self) -> None:
        last_open_attempt = 0.0
        frame_counter = 0
        fps_timer = time.monotonic()

        while self._running:
            if self._reconnect_requested:
                self._reconnect_requested = False
                self._camera_online = False
                self._release_capture()
                last_open_attempt = 0.0

            if self._paused:
                standby = self._build_standby_frame(
                    "CAMERA STREAM PAUSED",
                    "Click Resume Feed to continue live facial recognition.",
                )
                self._encode_output_frame(standby)
                time.sleep(0.1)
                continue

            if self._cap is None or not self._cap.isOpened():
                now = time.monotonic()
                if now - last_open_attempt >= 3.0:
                    last_open_attempt = now
                    self._cap = self._open_capture()
                    if self._cap is not None:
                        self._camera_online = True
                        self._last_error = None
                    else:
                        self._camera_online = False
                        self._last_error = (
                            "No accessible webcam detected. Check permissions or connect a camera."
                        )

                if self._cap is None:
                    standby = self._build_standby_frame(
                        "CAMERA OFFLINE / STANDBY",
                        "Connect a webcam or upload a photo in Register Person.",
                    )
                    self._encode_output_frame(standby)
                    time.sleep(0.12)
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._camera_online = False
                self._last_error = "Lost connection to webcam."
                self._release_capture()
                time.sleep(0.2)
                continue

            self._camera_online = True
            self._frame_height, self._frame_width = frame.shape[:2]

            with self._frame_lock:
                self._latest_raw_frame = frame.copy()

            # Draw latest detections onto display frame
            annotated = self._annotate_frame(frame)
            self._encode_output_frame(annotated)

            frame_counter += 1
            elapsed = time.monotonic() - fps_timer
            if elapsed >= 1.0:
                self._fps = round(frame_counter / elapsed, 1)
                frame_counter = 0
                fps_timer = time.monotonic()

            time.sleep(0.01)

    def _recognition_loop(self) -> None:
        """Run 0.25x scaled face detection and recognition without blocking video capture."""
        rec_counter = 0
        rec_timer = time.monotonic()

        while self._running:
            if self._paused or not self._camera_online:
                with self._det_lock:
                    self._detections = []
                time.sleep(0.15)
                continue

            with self._frame_lock:
                raw = None if self._latest_raw_frame is None else self._latest_raw_frame.copy()

            if raw is None:
                time.sleep(0.05)
                continue

            try:
                small = cv2.resize(
                    raw, (0, 0), fx=self.scale_factor, fy=self.scale_factor
                )
                rgb_small = np.ascontiguousarray(small[:, :, ::-1])

                with DLIB_LOCK:
                    face_locations = face_recognition.face_locations(rgb_small, model="hog")
                known_encodings, known_meta = self.encodings_manager.get_known_data()
                if face_locations and known_encodings:
                    with DLIB_LOCK:
                        face_encodings = face_recognition.face_encodings(
                            rgb_small, face_locations, model="small"
                        )
                else:
                    face_encodings = []

                inv_scale = 1.0 / self.scale_factor
                new_detections: List[Dict[str, Any]] = []

                for idx, (top, right, bottom, left) in enumerate(face_locations):
                    t = int(top * inv_scale)
                    r = int(right * inv_scale)
                    b = int(bottom * inv_scale)
                    l = int(left * inv_scale)

                    if known_encodings and idx < len(face_encodings):
                        face_enc = face_encodings[idx]
                        distances = face_recognition.face_distance(known_encodings, face_enc)
                        best_idx = int(np.argmin(distances))
                        best_dist = float(distances[best_idx])
                        confidence = distance_to_confidence(best_dist, threshold=self.tolerance)

                        if best_dist <= self.tolerance:
                            meta = known_meta[best_idx]
                            user_id = meta["user_id"]
                            name = meta["name"]
                            department = meta["department"]

                            logged, remaining = self._handle_attendance_hit(
                                user_id=user_id,
                                name=name,
                                department=department,
                                confidence=confidence,
                            )
                            new_detections.append(
                                {
                                    "box": (l, t, r, b),
                                    "known": True,
                                    "user_id": user_id,
                                    "name": name,
                                    "department": department,
                                    "confidence": confidence,
                                    "logged_now": logged,
                                    "cooldown_remaining": remaining,
                                }
                            )
                            continue

                    new_detections.append(
                        {
                            "box": (l, t, r, b),
                            "known": False,
                            "user_id": None,
                            "name": "Unknown",
                            "department": "Unregistered",
                            "confidence": 0.0,
                            "logged_now": False,
                            "cooldown_remaining": 0,
                        }
                    )

                with self._det_lock:
                    self._detections = new_detections
                    self._last_detection_ts = time.monotonic()

                rec_counter += 1
                elapsed = time.monotonic() - rec_timer
                if elapsed >= 1.0:
                    self._rec_fps = round(rec_counter / elapsed, 1)
                    rec_counter = 0
                    rec_timer = time.monotonic()

            except Exception as exc:
                print(f"[FaceAttendanceCamera] Recognition error: {exc}")

            time.sleep(0.15)

    def _handle_attendance_hit(
        self,
        user_id: str,
        name: str,
        department: str,
        confidence: float,
    ) -> Tuple[bool, int]:
        """Apply smart cooldown in memory + SQLite before logging attendance."""
        now_mono = time.monotonic()
        with self._cooldown_lock:
            cooldown = self.cooldown_seconds
            last_mono = self._last_logged_ts.get(user_id)
            if last_mono is not None and cooldown > 0:
                elapsed = now_mono - last_mono
                if elapsed < cooldown:
                    return False, int(max(1, cooldown - elapsed))

        logged, record, remaining = database.log_attendance(
            user_id=user_id,
            name=name,
            department=department,
            confidence=confidence,
            status="Present",
            cooldown_seconds=cooldown,
        )

        with self._cooldown_lock:
            if logged and record:
                self._last_logged_ts[user_id] = now_mono
                self._event_seq += 1
                self._recent_events.appendleft(
                    {
                        "seq": self._event_seq,
                        "type": "attendance_logged",
                        "user_id": user_id,
                        "name": name,
                        "department": department,
                        "confidence": confidence,
                        "timestamp": record["timestamp"],
                    }
                )
                return True, 0
            elif remaining > 0:
                # Sync in-memory cooldown from DB
                self._last_logged_ts[user_id] = now_mono - max(0, cooldown - remaining)
                return False, remaining

        return False, 0

    def _annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draw corner-bracket bounding boxes, confidence pills, and subtle HUD."""
        with self._det_lock:
            stale = (time.monotonic() - self._last_detection_ts) > 2.5
            detections = [] if stale else list(self._detections)

        for det in detections:
            left, top, right, bottom = det["box"]
            if det["known"]:
                # BGR colors: Emerald (#10b981 -> (129, 185, 16)) / Cyan-Emerald
                color = (145, 215, 52)
                label = f"{det['name']}  {det['confidence']:.1f}%"
                rem = det.get("cooldown_remaining", 0)
                if rem > 0:
                    mins, secs = divmod(rem, 60)
                    sub = f"{det['user_id']}  |  COOLDOWN {mins:02d}:{secs:02d}"
                else:
                    sub = f"{det['user_id']}  |  VERIFIED"
            else:
                # BGR Red/Rose (#f43f5e -> (94, 63, 244))
                color = (94, 63, 244)
                label = "Unknown"
                sub = "UNREGISTERED FACE"

            draw_corner_brackets(frame, left, top, right, bottom, color, thickness=2)
            draw_label_pill(frame, left, top, right, bottom, label, sub, color)

        return frame

    def _encode_output_frame(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._frame_lock:
                self._latest_annotated_jpeg = buf.tobytes()

    def generate_mjpeg(self):
        """Generator yielding multipart MJPEG frames for Flask Response."""
        while True:
            with self._frame_lock:
                jpeg_bytes = self._latest_annotated_jpeg

            if jpeg_bytes is None:
                standby = self._build_standby_frame(
                    "INITIALIZING CAMERA FEED",
                    "Preparing OpenCV capture & dlib encoding cache...",
                )
                ok, buf = cv2.imencode(".jpg", standby, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpeg_bytes = buf.tobytes() if ok else b""

            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            time.sleep(0.033)

    def get_latest_raw_frame_jpeg(self) -> Optional[bytes]:
        """Return latest raw unannotated frame as JPEG bytes for registration snapshot."""
        with self._frame_lock:
            if self._latest_raw_frame is None:
                return None
            frame = self._latest_raw_frame.copy()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return buf.tobytes() if ok else None

    def get_recent_events(self, since_seq: int = 0) -> List[Dict[str, Any]]:
        with self._cooldown_lock:
            return [e for e in self._recent_events if e["seq"] > since_seq]

    def get_status(self) -> Dict[str, Any]:
        with self._det_lock:
            active_faces = len(self._detections) if (time.monotonic() - self._last_detection_ts) <= 2.5 else 0
        return {
            "online": self._camera_online,
            "paused": self._paused,
            "fps": self._fps,
            "recognition_fps": self._rec_fps,
            "resolution": f"{self._frame_width}x{self._frame_height}",
            "active_faces": active_faces,
            "cooldown_seconds": self.cooldown_seconds,
            "tolerance": self.tolerance,
            "error": self._last_error,
        }
