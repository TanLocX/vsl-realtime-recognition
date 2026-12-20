import time
import warnings

import cv2
import mediapipe as mp
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# 21*3 (tay trái) + 21*3 (tay phải) + 2 (cờ has_left, has_right)
FEATURE_DIM = 21 * 3 + 21 * 3 + 2  # 128


def _normalize_hand(landmarks) -> np.ndarray:
    """Chuẩn hóa 21 điểm bàn tay theo cổ tay (điểm 0) và bán kính bàn tay."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark], dtype=np.float32)
    rel = pts - pts[0]
    scale = float(max(np.linalg.norm(rel, axis=1).max(), 1e-6))
    return (rel / scale).astype(np.float32).flatten()


class KeypointExtractor:
    """Trích xuất vector 128 chiều (2 bàn tay dùng MediaPipe Hands, chuẩn hóa theo cổ tay + cờ)."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.35,
    ):
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self.hands = self._mp_hands.Hands(
            max_num_hands=2,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, object]:
        """Nhận 1 frame BGR -> trả về (vector 128 chiều float32, results MediaPipe Hands)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        left_vec = np.zeros(21 * 3, dtype=np.float32)
        right_vec = np.zeros(21 * 3, dtype=np.float32)
        has_left, has_right = 0.0, 0.0
        best_l_score, best_r_score = -1.0, -1.0

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_lms, info in zip(results.multi_hand_landmarks, results.multi_handedness):
                cls = info.classification[0]
                # Hands mặc định ảnh lật gương -> trên ảnh gốc cần đảo Left/Right cho khớp giải phẫu
                if cls.label == "Right" and cls.score > best_l_score:
                    left_vec = _normalize_hand(hand_lms)
                    has_left = 1.0
                    best_l_score = cls.score
                elif cls.label == "Left" and cls.score > best_r_score:
                    right_vec = _normalize_hand(hand_lms)
                    has_right = 1.0
                    best_r_score = cls.score

        flags = np.array([has_left, has_right], dtype=np.float32)
        vec = np.concatenate([left_vec, right_vec, flags]).astype(np.float32)
        return vec, results

    def draw(self, frame_bgr: np.ndarray, results: object) -> None:
        """Vẽ khung xương 2 bàn tay lên frame để kiểm tra trực quan."""
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(frame_bgr, hand_lms, self._mp_hands.HAND_CONNECTIONS)

    def close(self) -> None:
        self.hands.close()


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    extractor = KeypointExtractor()
    prev_t = time.perf_counter()
    fps = 0.0
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            # Chạy MediaPipe trên frame gốc chưa lật để giữ đúng giải phẫu Tay Trái / Tay Phải
            vec, res = extractor.extract(frame)
            extractor.draw(frame, res)

            now = time.perf_counter()
            cur_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps = cur_fps if fps == 0.0 else (0.9 * fps + 0.1 * cur_fps)

            # Chỉ lật gương khi hiển thị preview để nhìn tự nhiên mà chữ vẫn thuận chiều
            display = cv2.flip(frame, 1)
            status = f"FPS: {fps:.1f} | L:{int(vec[-2])} R:{int(vec[-1])} | Vec:{vec.shape}"
            cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.imshow("extract.py (Hands) - Nhan Q hoac ESC de thoat", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()
