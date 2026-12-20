"""Dual-Window Real-Time 3D Motion Mirror + KLTN 1.1 Recognition Runner (Way A).

Opens ONE webcam (or video file) and runs KLTN 1.1's DynamicKeypointExtractor ONCE per frame:
  - Window 1 (OpenCV): KLTN 1.1 2-branch recognition (Hand 146d CNN+GRU + Head-shake 12d)
  - Window 2 (Edge/Chrome --app frameless window): Three.js VRM 1.0 Avatar / 3D Skeleton
    mirroring every movement in real time with zero webcam conflicts!

Zero original files outside D:\\vscode\\code\\KLTN_1.1\\avatar_3d_test\\ are modified.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import webbrowser

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
REST_CLIP_PATH = BASE_DIR / "motion_clips" / "words" / "rest.json"
KLTN_DYNAMIC_DIR = Path(r"D:\vscode\code\KLTN_1.1\dynamic")

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(KLTN_DYNAMIC_DIR) not in sys.path:
    sys.path.insert(0, str(KLTN_DYNAMIC_DIR))

from extract import DynamicKeypointExtractor, HEAD_YAW_IDX  # noqa: E402
from extract_video_motion import DynamicToVRMRetargeter  # noqa: E402
from predict import (  # noqa: E402
    _compute_motion,
    _extract_hand_features,
    _extract_head_features,
    _fuse_predictions,
)


class MirrorHub:
    """Thread-safe latest-frame broadcaster between Window 1 (OpenCV) and Window 2 (WebSocket)."""

    def __init__(self, mirror: bool = True, face_enabled: bool = True, labels: list[str] | None = None):
        self._lock = threading.Lock()
        self.latest_payload: dict[str, Any] | None = None
        self.frame_seq: int = 0
        self.mirror: bool = bool(mirror)
        self.face_enabled: bool = bool(face_enabled)
        self.client_count: int = 0
        self.labels: list[str] = list(labels or [])

    def publish(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.latest_payload = payload
            self.frame_seq += 1

    def snapshot(self) -> tuple[int, dict[str, Any] | None]:
        with self._lock:
            return self.frame_seq, self.latest_payload

    def set_mirror(self, value: bool) -> None:
        with self._lock:
            self.mirror = bool(value)

    def get_mirror(self) -> bool:
        with self._lock:
            return self.mirror

    def adjust_clients(self, delta: int) -> None:
        with self._lock:
            self.client_count = max(0, self.client_count + delta)


def create_mirror_app(hub: MirrorHub) -> FastAPI:
    """Create the embedded FastAPI app serving Window 2 (/mirror) and /ws/live_mirror."""
    app = FastAPI(title="KLTN 1.1 Dual-Window 3D Mirror", version="1.0.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    @app.get("/mirror")
    def serve_mirror() -> FileResponse:
        mirror_html = STATIC_DIR / "mirror.html"
        return FileResponse(str(mirror_html))

    @app.get("/api/rest-pose")
    def get_rest_pose() -> JSONResponse:
        if REST_CLIP_PATH.exists():
            return JSONResponse(json.loads(REST_CLIP_PATH.read_text(encoding="utf-8")))
        return JSONResponse({"gloss": "rest", "frames": [{"t": 0.0, "bones": {}, "expressions": {}}]})

    @app.get("/api/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "mirror": hub.get_mirror(),
                "clients": hub.client_count,
                "frame_seq": hub.frame_seq,
                "face_enabled": hub.face_enabled,
                "labels": hub.labels,
            }
        )

    @app.websocket("/ws/live_mirror")
    async def ws_live_mirror(ws: WebSocket) -> None:
        await ws.accept()
        hub.adjust_clients(+1)
        last_sent = -1
        stop_event = asyncio.Event()

        async def sender_loop() -> None:
            nonlocal last_sent
            while not stop_event.is_set():
                seq, payload = hub.snapshot()
                if payload is not None and seq != last_sent:
                    last_sent = seq
                    msg = dict(payload)
                    msg["mirror"] = hub.get_mirror()
                    await ws.send_json(msg)
                await asyncio.sleep(1.0 / 32.0)

        async def receiver_loop() -> None:
            while not stop_event.is_set():
                try:
                    data = await ws.receive_json()
                except Exception:
                    stop_event.set()
                    break
                if isinstance(data, dict) and "mirror" in data:
                    hub.set_mirror(bool(data["mirror"]))

        sender_task = asyncio.create_task(sender_loop())
        receiver_task = asyncio.create_task(receiver_loop())
        try:
            done, pending = await asyncio.wait(
                [sender_task, receiver_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            hub.adjust_clients(-1)

    return app


def load_kltn_models(model_path: Path) -> dict[str, Any]:
    """Load KLTN 1.1 Keras hand model + optional head-shake model + meta.json identically to predict.py."""
    meta_path = model_path.with_name("meta.json")
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Thiếu {model_path} hoặc {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels: list[str] = meta["labels"]
    seq_len: int = int(meta["seq_len"])
    feat_dim: int = int(meta["feature_dim"])

    model = keras.models.load_model(model_path)

    @tf.function(input_signature=[tf.TensorSpec(shape=(1, seq_len, feat_dim), dtype=tf.float32)])
    def infer_fn(x):
        return model(x, training=False)

    infer_fn(tf.zeros((1, seq_len, feat_dim), dtype=tf.float32))

    head_infer_fn = None
    head_model_name = meta.get("head_model")
    if head_model_name:
        head_model_path = model_path.with_name(head_model_name)
        if head_model_path.exists():
            head_feat_dim = int(meta.get("head_feature_dim", 12))
            head_model = keras.models.load_model(head_model_path)

            @tf.function(input_signature=[tf.TensorSpec(shape=(1, seq_len, head_feat_dim), dtype=tf.float32)])
            def _head_infer(x):
                return head_model(x, training=False)

            _head_infer(tf.zeros((1, seq_len, head_feat_dim), dtype=tf.float32))
            head_infer_fn = _head_infer

    return {
        "meta": meta,
        "labels": labels,
        "seq_len": seq_len,
        "feat_dim": feat_dim,
        "infer_fn": infer_fn,
        "head_infer_fn": head_infer_fn,
        "head_label": meta.get("head_label", "khong"),
        "negatable_set": {s.strip().lower() for s in meta.get("negatable_labels", []) if s.strip()},
        "require_shake_set": {s.strip().lower() for s in meta.get("require_shake_labels", []) if s.strip()},
    }


def launch_window_2(url: str) -> subprocess.Popen[Any] | None:
    """Open frameless desktop app Window 2 using Edge (preferred) or Chrome, fallback to default browser."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if Path(exe).exists():
            try:
                return subprocess.Popen(
                    [exe, f"--app={url}", "--window-size=680,760", "--window-position=720,60"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                continue
    webbrowser.open(url)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy 2 cửa sổ song song: Nhận diện KLTN 1.1 + Nhân vật 3D bắt chước")
    parser.add_argument("--cam", type=int, default=1, help="Chỉ số camera (mặc định 1 = cam laptop USB2.0 HD UVC WebCam)")
    parser.add_argument("--video", type=str, default=None, help="Tùy chọn đường dẫn video để test không cần webcam")
    parser.add_argument("--model", type=str, default=str(KLTN_DYNAMIC_DIR / "model.keras"), help="Đường dẫn model.keras KLTN 1.1")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--head-threshold", type=float, default=0.70)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--hold", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=1.2)
    parser.add_argument("--motion-min", type=float, default=0.012)
    parser.add_argument("--head-motion-min", type=float, default=0.008)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--no-mirror", action="store_true", help="Tắt chế độ soi gương (khớp giải phẫu 1:1)")
    parser.add_argument("--no-face", action="store_true", help="Tắt FaceMesh để tối ưu FPS tối đa")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở cửa sổ 3D")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_kltn_models(Path(args.model))
    labels = bundle["labels"]
    seq_len = bundle["seq_len"]
    feat_dim = bundle["feat_dim"]
    infer_fn = bundle["infer_fn"]
    head_infer_fn = bundle["head_infer_fn"]
    head_label = bundle["head_label"]
    negatable_set = bundle["negatable_set"]
    require_shake_set = bundle["require_shake_set"]

    hub = MirrorHub(
        mirror=not args.no_mirror,
        face_enabled=not args.no_face,
        labels=labels,
    )
    app = create_mirror_app(hub)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    mirror_url = f"http://{args.host}:{args.port}/mirror"
    print(f"[Dual-Window] Server 3D Mirror san sang tai: {mirror_url}")
    if not args.no_browser:
        # Wait briefly so socket binds cleanly before Edge connects
        time.sleep(0.55)
        launch_window_2(mirror_url)

    cam_idx = args.cam
    source: int | str = args.video if args.video else cam_idx
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        server.should_exit = True
        raise SystemExit(f"Không mở được nguồn hình: {source}")

    ext = DynamicKeypointExtractor()
    retargeter = DynamicToVRMRetargeter(smooth_alpha=0.52)
    face_mesh = (
        None
        if args.no_face
        else mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.45,
        )
    )
    last_face_res = None

    win_name = "Cua so 1 - Nhan dien KLTN 1.1 (2 nhanh)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 670, 520)
    cv2.moveWindow(win_name, 30, 60)

    window: deque[np.ndarray] = deque(maxlen=seq_len)
    history: deque[str] = deque(maxlen=6)
    smooth_probs: np.ndarray | None = None
    smooth_head_prob, is_shaking = 0.0, False
    hand_pred, hand_conf = "IDLE", 0.0
    pred, conf, is_active = "...", 0.0, False
    candidate, hold_count, last_trigger_t = None, 0, 0.0
    motion, head_motion, locked_label = 0.0, 0.0, None
    frame_idx, prev_t, fps = 0, time.perf_counter(), 0.0

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                if args.video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            h, w = frame.shape[:2]
            vec, res = ext.extract(frame)
            hand_res, pose_res = res

            # Optional FaceMesh every 2nd frame for subtle eyebrow/mouth expressions
            if face_mesh is not None and (frame_idx % 2 == 0):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                last_face_res = face_mesh.process(rgb)

            ext.draw(frame, res)
            window.append(vec)
            frame_idx += 1
            now = time.perf_counter()

            if len(window) == seq_len and frame_idx % args.stride == 0:
                seq_arr = np.asarray(window, dtype=np.float32)
                motion, head_motion = _compute_motion(seq_arr)

                if motion < args.motion_min and head_motion < args.head_motion_min:
                    pred, conf, is_active = "IDLE (static)", 0.0, False
                    hand_pred, hand_conf = "IDLE", 0.0
                    smooth_probs, smooth_head_prob, is_shaking = None, 0.0, False
                    candidate, hold_count, locked_label = None, 0, None
                else:
                    has_any_hand = bool(seq_arr[-20:, -2:].max() > 0.5)
                    if has_any_hand and motion >= args.motion_min * 0.5:
                        hand_in = _extract_hand_features(seq_arr, feat_dim)[None, ...]
                        probs = infer_fn(tf.convert_to_tensor(hand_in, dtype=tf.float32)).numpy()[0]
                        smooth_probs = probs if smooth_probs is None else (args.alpha * probs + (1.0 - args.alpha) * smooth_probs)
                        best_idx = int(np.argmax(smooth_probs))
                        hand_conf = float(smooth_probs[best_idx])
                        hand_pred = labels[best_idx]
                        hand_active = (hand_pred.lower() != "no_gesture") and (hand_conf >= args.threshold)
                    else:
                        smooth_probs = None
                        hand_pred, hand_conf, hand_active = "no_gesture", 0.0, False

                    if head_infer_fn is not None:
                        head_in = _extract_head_features(seq_arr)[None, ...]
                        raw_head_p = float(head_infer_fn(tf.convert_to_tensor(head_in, dtype=tf.float32)).numpy()[0, 0])
                        smooth_head_prob = args.alpha * raw_head_p + (1.0 - args.alpha) * smooth_head_prob
                        is_shaking = (smooth_head_prob >= args.head_threshold) and (head_motion >= args.head_motion_min * 0.5)
                    else:
                        smooth_head_prob, is_shaking = 0.0, False

                    pred, conf, is_active = _fuse_predictions(
                        hand_pred, hand_conf, hand_active, has_any_hand, motion,
                        args.motion_min, is_shaking, smooth_head_prob, head_label,
                        negatable_set, require_shake_set,
                    )

                    if is_active:
                        if pred != locked_label:
                            hold_count = hold_count + 1 if pred == candidate else 1
                            candidate = pred
                            if hold_count >= args.hold and (now - last_trigger_t) >= args.cooldown:
                                history.append(pred)
                                last_trigger_t = now
                                locked_label = pred
                                hold_count = 0
                    else:
                        candidate, hold_count, locked_label = None, 0, None

            # Zero-extra-MediaPipe 3D retargeting pushed to Window 2
            cur_mirror = hub.get_mirror()
            pose_pkt = retargeter.solve(
                hand_res=hand_res,
                pose_res=pose_res,
                face_res=last_face_res,
                width=w,
                height=h,
                mirror=cur_mirror,
            )
            pose_pkt["recognition"] = {
                "pred": f"Dang nap buffer ({len(window)}/{seq_len})" if len(window) < seq_len else pred,
                "conf": round(float(conf), 3),
                "is_active": bool(is_active),
                "hand_pred": hand_pred,
                "hand_conf": round(float(hand_conf), 3),
                "is_shaking": bool(is_shaking),
                "head_prob": round(float(smooth_head_prob), 3),
                "history": list(history),
            }
            hub.publish(pose_pkt)

            cur_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps = cur_fps if fps == 0.0 else (0.9 * fps + 0.1 * cur_fps)

            display = cv2.flip(frame, 1)
            if len(window) < seq_len:
                status_txt, color = f"Dang nap buffer... ({len(window)}/{seq_len})", (200, 200, 200)
            elif is_active:
                status_txt, color = f"{pred} ({conf:.2f})", (0, 255, 0)
            else:
                status_txt, color = f"... ({pred}: {conf:.2f})", (0, 255, 255)

            mirror_txt = "GUONG" if cur_mirror else "1:1"
            cv2.putText(
                display,
                f"FPS: {fps:.1f} | M:{motion:.4f} H:{head_motion:.4f} | 3D:{hub.client_count}c ({mirror_txt})",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
            )
            cv2.putText(display, status_txt, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.88, color, 2)
            shake_txt = "YES" if is_shaking else "no"
            cv2.putText(
                display,
                f"Hand: {hand_pred} ({hand_conf:.2f}) | Shake: {shake_txt} ({smooth_head_prob:.2f})",
                (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 255, 180) if is_shaking else (210, 210, 210), 2,
            )
            hist_str = " -> ".join(history) if history else "(chua co)"
            cv2.putText(
                display,
                f"Lich su: {hist_str} | [V] Cam {cam_idx} | [M] Guong | [C] Xoa | [Q] Thoat",
                (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 100), 2,
            )
            cv2.imshow(win_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                history.clear()
            elif key in (ord("m"), ord("M")):
                hub.set_mirror(not cur_mirror)
            elif key in (ord("v"), ord("V")) and not args.video:
                next_cam = 0 if cam_idx == 1 else 1
                new_cap = cv2.VideoCapture(next_cam)
                if new_cap.isOpened():
                    cap.release()
                    cap = new_cap
                    cam_idx = next_cam
                    print(f"[Dual-Window] Da chuyen sang camera {cam_idx}")
                else:
                    new_cap.release()
            elif key in (ord("q"), 27):
                break
    finally:
        server.should_exit = True
        if face_mesh is not None:
            face_mesh.close()
        ext.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
