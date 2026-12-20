import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from extract import DynamicKeypointExtractor, HEAD_YAW_IDX


HEAD_DIM = 6


def parse_args() -> argparse.Namespace:
    default_model = str(Path(__file__).resolve().parent / "model.keras")
    parser = argparse.ArgumentParser(description="Nhận diện cử chỉ động 2 nhánh (Tay + Lắc đầu) từ webcam")
    parser.add_argument("--model", default=default_model, help="Đường dẫn file model tay .keras")
    parser.add_argument("--threshold", type=float, default=0.75, help="Ngưỡng xác suất tối thiểu cho cử chỉ tay")
    parser.add_argument("--head-threshold", type=float, default=0.70, help="Ngưỡng xác suất nhận diện lắc đầu (nhánh đầu)")
    parser.add_argument("--negatable", type=str, default=None, help="Ghi đè danh sách nhãn được ghép phủ định (cách nhau bởi dấu phẩy)")
    parser.add_argument("--require-shake", type=str, default=None, help="Ghi đè danh sách nhãn bắt buộc kèm lắc đầu mới chốt (cách nhau bởi dấu phẩy)")
    parser.add_argument("--stride", type=int, default=2, help="Chạy suy luận mỗi N frame sau khi đủ buffer")
    parser.add_argument("--alpha", type=float, default=0.4, help="Hệ số làm mượt EMA trên xác suất")
    parser.add_argument("--hold", type=int, default=3, help="Số lần suy luận liên tiếp để chốt 1 cử chỉ")
    parser.add_argument("--cooldown", type=float, default=1.2, help="Thời gian nghỉ trước khi chốt lần tiếp theo (giây)")
    parser.add_argument("--motion-min", type=float, default=0.012, help="Ngưỡng chuyển động tay tối thiểu (dưới mức này = đứng yên)")
    parser.add_argument("--head-motion-min", type=float, default=0.008, help="Ngưỡng chuyển động đầu tối thiểu (cho cử chỉ lắc đầu)")
    parser.add_argument("--cam", type=int, default=0, help="Chỉ số camera (mặc định 0)")
    return parser.parse_args()


def _extract_hand_features(seq: np.ndarray, expected_dim: int) -> np.ndarray:
    """Cắt bỏ 6 chiều đầu khi model tay dùng 146 chiều; giữ tương thích model 152 chiều cũ."""
    if expected_dim < seq.shape[-1] and seq.shape[-1] >= HEAD_YAW_IDX + HEAD_DIM + 2:
        return np.concatenate([seq[..., :HEAD_YAW_IDX], seq[..., HEAD_YAW_IDX + HEAD_DIM :]], axis=-1).astype(np.float32)
    return seq.astype(np.float32)


def _extract_head_features(seq: np.ndarray) -> np.ndarray:
    """Trích 6 chiều hướng đầu + 6 chiều vận tốc -> (T, 12)."""
    head = seq[..., HEAD_YAW_IDX : HEAD_YAW_IDX + HEAD_DIM].astype(np.float32)
    vel = np.diff(head, axis=-2, prepend=head[..., :1, :])
    return np.concatenate([head, vel], axis=-1).astype(np.float32)


def _compute_motion(seq: np.ndarray, tail: int = 20) -> tuple[float, float]:
    """Đo độ biến thiên riêng của cụm tay/thân (không lẫn đầu) và cụm hướng đầu trên tail frame cuối."""
    hand_motion = float(np.abs(np.diff(seq[-tail:, :HEAD_YAW_IDX], axis=0)).mean())
    head_motion = (
        float(np.abs(np.diff(seq[-tail:, HEAD_YAW_IDX : HEAD_YAW_IDX + HEAD_DIM], axis=0)).mean())
        if seq.shape[1] >= HEAD_YAW_IDX + HEAD_DIM
        else 0.0
    )
    return hand_motion, head_motion


def _fuse_predictions(
    hand_pred: str,
    hand_conf: float,
    hand_active: bool,
    has_any_hand: bool,
    hand_motion: float,
    motion_min: float,
    is_shaking: bool,
    head_prob: float,
    head_label: str,
    negatable_set: set[str],
    require_shake_set: set[str],
) -> tuple[str, float, bool]:
    """Ghép kết quả nhánh tay và nhánh lắc đầu theo quy tắc phủ định VSL."""
    if hand_active:
        low_pred = hand_pred.lower()
        if low_pred in require_shake_set:
            if is_shaking:
                return hand_pred, min(hand_conf, head_prob), True
            return hand_pred, hand_conf, False
        if is_shaking and low_pred in negatable_set:
            return f"{head_label}_{hand_pred}", min(hand_conf, head_prob), True
        return hand_pred, hand_conf, True
    if is_shaking and (not has_any_hand or hand_motion < motion_min):
        return head_label, head_prob, True
    return hand_pred, hand_conf, False


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    meta_path = model_path.with_name("meta.json")
    if not model_path.exists() or not meta_path.exists():
        raise SystemExit(f"Thiếu {model_path} hoặc {meta_path}. Hãy chạy dynamic/train.py trước.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels: list[str] = meta["labels"]
    seq_len: int = int(meta["seq_len"])
    feat_dim: int = int(meta["feature_dim"])

    model = keras.models.load_model(model_path)

    @tf.function(input_signature=[tf.TensorSpec(shape=(1, seq_len, feat_dim), dtype=tf.float32)])
    def infer_fn(x):
        return model(x, training=False)

    # Warm-up 1 lần để biên dịch đồ thị và tránh khựng frame đầu khi bật webcam
    infer_fn(tf.zeros((1, seq_len, feat_dim), dtype=tf.float32))

    head_label: str = meta.get("head_label", "khong")
    raw_neg = args.negatable.split(",") if args.negatable is not None else meta.get("negatable_labels", [])
    negatable_set = {s.strip().lower() for s in raw_neg if s.strip()}
    raw_req = args.require_shake.split(",") if args.require_shake is not None else meta.get("require_shake_labels", [])
    require_shake_set = {s.strip().lower() for s in raw_req if s.strip()}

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

    cap = cv2.VideoCapture(args.cam)
    ext = DynamicKeypointExtractor()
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
                break

            vec, res = ext.extract(frame)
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

                    # Nhánh 1: Cử chỉ tay (146 chiều)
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

                    # Nhánh 2: Lắc đầu (12 chiều)
                    if head_infer_fn is not None:
                        head_in = _extract_head_features(seq_arr)[None, ...]
                        raw_head_p = float(head_infer_fn(tf.convert_to_tensor(head_in, dtype=tf.float32)).numpy()[0, 0])
                        smooth_head_prob = args.alpha * raw_head_p + (1.0 - args.alpha) * smooth_head_prob
                        is_shaking = (smooth_head_prob >= args.head_threshold) and (head_motion >= args.head_motion_min * 0.5)
                    else:
                        smooth_head_prob, is_shaking = 0.0, False

                    pred, conf, is_active = _fuse_predictions(
                        hand_pred, hand_conf, hand_active, has_any_hand, motion,
                        args.motion_min, is_shaking, smooth_head_prob, head_label, negatable_set,
                        require_shake_set,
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

            cv2.putText(display, f"FPS: {fps:.1f} | M:{motion:.4f} H:{head_motion:.4f} | L:{int(vec[-2])} R:{int(vec[-1])}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            cv2.putText(display, status_txt, (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            shake_txt = "YES" if is_shaking else "no"
            cv2.putText(display, f"Hand: {hand_pred} ({hand_conf:.2f}) | Shake: {shake_txt} ({smooth_head_prob:.2f})",
                        (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 255, 180) if is_shaking else (210, 210, 210), 2)
            hist_str = " -> ".join(history) if history else "(chua co)"
            cv2.putText(display, f"Lich su: {hist_str} | [C] Xoa | [Q] Thoat",
                        (10, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 100), 2)
            cv2.imshow("dynamic/predict.py - Nhan dien 2 nhanh (Tay + Dau)", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                history.clear()
            elif key in (ord("q"), 27):
                break
    finally:
        ext.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
