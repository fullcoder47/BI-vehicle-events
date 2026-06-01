import os
import time
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import pandas as pd
import yt_dlp
from ultralytics import YOLO

import config

os.makedirs("reports", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


@dataclass
class SharedState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    running: bool = False
    source: str = config.DEFAULT_SOURCE
    latest_frame_jpeg: bytes | None = None
    total_count: int = 0
    frame_number: int = 0
    fps: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    active_tracks: int = 0
    last_error: str = ""

    def snapshot(self):
        with self.lock:
            return {
                "running": self.running,
                "source": str(self.source),
                "total_count": self.total_count,
                "frame_number": self.frame_number,
                "fps": self.fps,
                "events": len(self.events),
                "active_tracks": self.active_tracks,
                "last_error": self.last_error,
            }


STATE = SharedState()


def get_youtube_stream_url(url: str) -> str:
    ydl_opts = {
        "format": "best[height<=720]/best[height<=480]/best",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        formats = info.get("formats", [])
        candidates = []
        for f in formats:
            u = f.get("url")
            if not u or f.get("vcodec") == "none":
                continue
            h = f.get("height") or 0
            if h and h > 720:
                continue
            candidates.append({"url": u, "height": h, "ext": f.get("ext") or ""})
        if not candidates:
            return info.get("url", url)
        candidates.sort(key=lambda x: (x["ext"] == "mp4", x["height"]), reverse=True)
        return candidates[0]["url"]


def open_capture(src):
    source = src
    if isinstance(src, str) and ("youtube.com" in src or "youtu.be" in src):
        source = get_youtube_stream_url(src)
    elif isinstance(src, str) and src.isdigit():
        source = int(src)

    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def resize_frame(frame, width):
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    ratio = width / w
    return cv2.resize(frame, (width, int(h * ratio)), interpolation=cv2.INTER_AREA)


def crossed_line(prev_y, current_y, line_y):
    if prev_y is None:
        return False
    return (prev_y < line_y <= current_y) or (prev_y > line_y >= current_y)


class SurveillanceProcessor:
    def __init__(self):
        self.thread = None
        self.stop_event = threading.Event()
        self.model = None
        self.track_history: dict[int, list[tuple[int, int]]] = {}
        self.previous_y: dict[int, int] = {}
        self.counted_ids: set[int] = set()
        self.visual_tracks: dict[int, dict[str, Any]] = {}

    def load_model(self):
        if self.model is None:
            self.model = YOLO("yolov8n.pt")
        return self.model

    def reset(self):
        with STATE.lock:
            STATE.total_count = 0
            STATE.frame_number = 0
            STATE.fps = 0
            STATE.events = []
            STATE.active_tracks = 0
            STATE.last_error = ""
            STATE.latest_frame_jpeg = None
        self.track_history = {}
        self.previous_y = {}
        self.counted_ids = set()
        self.visual_tracks = {}
        pd.DataFrame([]).to_csv(config.REPORT_PATH, index=False)

    def start_background(self, source):
        self.stop()
        self.stop_event.clear()
        self.reset()
        with STATE.lock:
            STATE.source = str(source)
            STATE.running = True
        self.thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        with STATE.lock:
            STATE.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)

    def save_events(self):
        with STATE.lock:
            events = list(STATE.events)
        if events:
            pd.DataFrame(events).to_csv(config.REPORT_PATH, index=False)

    def _add_event(self, track_id, class_name, confidence, frame_number, start_time, event_name="detected_boxed_vehicle"):
        """Add one BI event. In final mode we count each unique boxed vehicle once.
        This includes vehicles that are stopped or parked, because counting is based on
        successful bounding-box tracking, not line crossing.
        """
        with STATE.lock:
            STATE.total_count += 1
            event = {
                "event_id": len(STATE.events) + 1,
                "track_id": track_id,
                "object_type": class_name,
                "confidence": round(confidence, 3),
                "frame_number": frame_number,
                "time_seconds": round(time.time() - start_time, 2),
                "event": event_name,
                "date_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            STATE.events.append(event)
        self.save_events()

    def _draw_smooth_tracks(self, frame):
        """Draw cached tracks on every frame. This removes box/line flickering."""
        alive = {}
        for track_id, data in self.visual_tracks.items():
            age = data.get("age", 0) + 1
            data["age"] = age
            if age > config.DRAW_STALE_FRAMES:
                continue
            alive[track_id] = data

            x1, y1, x2, y2 = data["box"]
            class_name = data["class_name"]
            confidence = data["confidence"]
            counted = track_id in self.counted_ids
            color = (0, 255, 0) if counted else (255, 0, 0)

            # Slightly thinner lines look smoother in browser MJPEG
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID {track_id} | {class_name} {confidence:.2f}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            cx, cy = data["center"]
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            pts = self.track_history.get(track_id, [])
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (0, 255, 255), 2)

        self.visual_tracks = alive

    def _run(self, source):
        model = self.load_model()
        cap = open_capture(source)
        if not cap or not cap.isOpened():
            with STATE.lock:
                STATE.last_error = "Video source ochilmadi. URL, webcam index yoki file pathni tekshiring."
                STATE.running = False
            return

        frame_number = 0
        fps_counter = 0
        fps_time = time.time()
        start_time = time.time()

        while not self.stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                # For live stream, try reading again instead of killing the app
                time.sleep(0.08)
                continue

            frame_number += 1
            fps_counter += 1
            if time.time() - fps_time >= 1:
                with STATE.lock:
                    STATE.fps = fps_counter
                fps_counter = 0
                fps_time = time.time()

            frame = resize_frame(frame, config.OUTPUT_WIDTH)
            h, w = frame.shape[:2]
            line_y = int(h * config.LINE_Y_RATIO)

            # Run heavy YOLO only every N frames, but draw cached tracks on EVERY frame.
            if frame_number % config.FRAME_SKIP == 0:
                try:
                    results = model.track(
                        frame,
                        persist=True,
                        conf=config.CONFIDENCE_LIMIT,
                        imgsz=config.YOLO_IMAGE_SIZE,
                        verbose=False,
                        tracker="bytetrack.yaml",
                    )[0]

                    if results.boxes is not None:
                        seen_now: set[int] = set()
                        for box in results.boxes:
                            cls_id = int(box.cls[0])
                            class_name = model.names[cls_id]
                            if class_name not in config.VEHICLE_CLASSES:
                                continue
                            if box.id is None:
                                continue

                            track_id = int(box.id[0])
                            seen_now.add(track_id)
                            confidence = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                            self.track_history.setdefault(track_id, []).append((cx, cy))
                            self.track_history[track_id] = self.track_history[track_id][-config.MAX_TRAJECTORY:]

                            # FINAL COUNTING LOGIC:
                            # Count every unique vehicle once as soon as YOLO draws a bounding box.
                            # This also counts stationary vehicles because movement/line crossing is not required.
                            if config.COUNT_MODE == "unique_boxed":
                                if track_id not in self.counted_ids:
                                    self.counted_ids.add(track_id)
                                    self._add_event(track_id, class_name, confidence, frame_number, start_time, "detected_boxed_vehicle")
                            else:
                                prev_y = self.previous_y.get(track_id)
                                if crossed_line(prev_y, cy, line_y) and track_id not in self.counted_ids:
                                    self.counted_ids.add(track_id)
                                    self._add_event(track_id, class_name, confidence, frame_number, start_time, "crossed_virtual_line")

                            self.previous_y[track_id] = cy

                            # Cache visual state; age=0 means fresh detection.
                            self.visual_tracks[track_id] = {
                                "box": (x1, y1, x2, y2),
                                "center": (cx, cy),
                                "class_name": class_name,
                                "confidence": confidence,
                                "age": 0,
                            }

                except Exception as e:
                    with STATE.lock:
                        STATE.last_error = str(e)

            # Draw stable/cached detections every frame: no pirpirash.
            self._draw_smooth_tracks(frame)

            # Virtual line is logically in the middle but hidden by default.
            # Enable SHOW_VIRTUAL_LINE=True in config.py only if teacher wants to see the line.
            if getattr(config, "SHOW_VIRTUAL_LINE", False):
                cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    "Virtual Detection Line",
                    (25, max(30, line_y - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )
            with STATE.lock:
                count = STATE.total_count
                fps = STATE.fps
                STATE.frame_number = frame_number
                STATE.active_tracks = len(self.visual_tracks)

            cv2.rectangle(frame, (15, 15), (520, 140), (0, 0, 0), -1)
            cv2.putText(frame, "AI Smart Surveillance BI", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(frame, f"Detected Vehicles: {count}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {frame_number} | FPS: {fps}", (30, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
            if ok:
                with STATE.lock:
                    STATE.latest_frame_jpeg = jpg.tobytes()

        cap.release()
        with STATE.lock:
            STATE.running = False


PROCESSOR = SurveillanceProcessor()
