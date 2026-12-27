"""抓取监控 Web 界面：后台读取只读 RGB 预览流，叠加检测标记并由本机 HTTP 提供页面。

不发布舵机命令；页面按钮只把任务请求放入键盘控制器队列，由键盘控制器统一执行。
"""
from __future__ import annotations

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np

import realtime_vision as rv
from realtime_grasp import SCRIPT


class GraspDashboard:
    def __init__(self, port: int = 8080, host: str = "0.0.0.0"):
        self.port, self.host = int(port), host
        self.commands: queue.Queue[str] = queue.Queue(maxsize=4)
        self._lock = threading.Lock()
        self._raw_cond = threading.Condition(self._lock)
        self._raw_frame = None
        self._raw_payload: dict = {}
        self._raw_sequence = 0
        self._stop = threading.Event()
        self._frame = b""
        self._info: dict = {}
        self._state = {"state": "starting", "detail": "界面启动中", "updated": time.time(), "history": [], "target": {}, "preview_fps": 0.0}
        self._preview: threading.Thread | None = None
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._last_frame_s = 0.0

    def update_state(self, state: str, detail: str = "") -> None:
        state = str(state).lower()
        with self._lock:
            if state == self._state.get("state") and (not detail or detail == self._state.get("detail")):
                return
            self._state["state"] = state
            self._state["detail"] = detail
            self._state["updated"] = time.time()
            history = self._state.setdefault("history", [])
            history.append({"state": state, "detail": detail, "time": self._state["updated"]})
            del history[:-12]

    def snapshot(self) -> tuple[bytes, dict]:
        with self._lock:
            return self._frame, json.loads(json.dumps(self._state, ensure_ascii=False))

    def wait_raw_frame(self, after_sequence: int, timeout: float = 4.0):
        """供抓取控制器读取最新原始帧；只返回序号更新的帧，绝不复用旧画面。"""
        with self._raw_cond:
            if not self._raw_cond.wait_for(lambda: self._raw_sequence > after_sequence, timeout=timeout):
                raise TimeoutError("no fresh preview frame")
            return self._raw_frame.copy(), dict(self._raw_payload), self._raw_sequence

    def start(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def send_bytes(self, code: int, content_type: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                route = urlparse(self.path).path
                if route in ("/", "/index.html"):
                    self.send_bytes(200, "text/html; charset=utf-8", HTML_PATH.read_bytes())
                elif route == "/api/state":
                    _, state = owner.snapshot()
                    self.send_bytes(200, "application/json; charset=utf-8", json.dumps(state, ensure_ascii=False).encode("utf-8"))
                elif route == "/api/frame.jpg":
                    frame, _ = owner.snapshot()
                    if not frame:
                        self.send_bytes(503, "text/plain", b"preview_starting")
                    else:
                        self.send_bytes(200, "image/jpeg", frame)
                else:
                    self.send_bytes(404, "application/json", b'{"error":"not_found"}')

            def do_POST(self):
                if urlparse(self.path).path != "/api/control":
                    self.send_bytes(404, "application/json", b'{"error":"not_found"}')
                    return
                action = urlparse(self.path).query.removeprefix("action=").strip().lower()
                if action not in ("home", "grasp", "open", "quit"):
                    self.send_bytes(400, "application/json", b'{"error":"invalid_action"}')
                    return
                try:
                    owner.commands.put_nowait(action)
                    reply = {"queued": True, "action": action}
                except queue.Full:
                    reply = {"queued": False, "error": "command_queue_full"}
                self.send_bytes(200, "application/json; charset=utf-8", json.dumps(reply).encode("utf-8"))

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self._server_thread = threading.Thread(target=self._server.serve_forever, name="dashboard-http", daemon=True)
        self._server_thread.start()
        self._preview = threading.Thread(target=self._preview_loop, name="dashboard-camera", daemon=True)
        self._preview.start()
        self.update_state("ready", "等待 H 回 home 或 Space 抓取")

    def _preview_loop(self) -> None:
        env = dict(**__import__("os").environ)
        env.pop("ROS_DOMAIN_ID", None)
        env.pop("ROS_LOCALHOST_ONLY", None)
        env["PYTHONUNBUFFERED"] = "1"
        proc = None
        while not self._stop.is_set():
            try:
                proc = subprocess.Popen([sys.executable, "-B", SCRIPT, "--camera-stream"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, bufsize=1)
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    if not line.startswith("{"):
                        continue
                    payload = json.loads(line)
                    if not payload.get("ok"):
                        continue
                    raw = base64.b64decode(payload["rgb_jpeg_b64"])
                    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    k = np.asarray(payload.get("k", []), dtype=float)
                    if k.size != 9:
                        continue
                    with self._raw_cond:
                        self._raw_sequence += 1
                        self._raw_frame = frame
                        self._raw_payload = {key: payload.get(key) for key in ("k", "d", "width", "height", "stamp_ns")}
                        self._raw_cond.notify_all()
                    annotated, info = rv.annotate_target(frame, k.reshape(3, 3), np.asarray(payload.get("d", []), dtype=float))
                    ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 84])
                    if not ok:
                        continue
                    now = time.monotonic()
                    fps = 1.0 / (now - self._last_frame_s) if self._last_frame_s and now > self._last_frame_s else 0.0
                    self._last_frame_s = now
                    with self._lock:
                        self._frame = jpg.tobytes()
                        self._info = info
                        self._state["target"] = info
                        self._state["preview_fps"] = round(fps, 1)
                        self._state["frame_time"] = time.time()
                        self._state["camera_ok"] = True
            except BaseException as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._state["camera_ok"] = False
                        self._state["camera_error"] = f"{type(exc).__name__}: {exc}"
                    time.sleep(0.8)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1)
                    except Exception:
                        proc.kill()
            if not self._stop.is_set():
                time.sleep(0.5)

    def close(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


HTML_PATH = Path(__file__).resolve().parent / "grasp_dashboard.html"
