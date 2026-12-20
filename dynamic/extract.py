import argparse
import time
import warnings

import cv2
import mediapipe as mp
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# Mốc thân & đầu trong Pose: mũi (0), mắt (2, 5), tai (7, 8), vai (11, 12), khuỷu tay (13, 14)
HEAD_BODY_IDS = (0, 2, 5, 7, 8, 11, 12, 13, 14)
# 63 (tay trái) + 63 (tay phải) + 12 (vị trí 2 cổ tay) + 6 (2 khuỷu tay) + 6 (hướng đầu) + 2 (cờ)
FEATURE_DIM = 21 * 3 + 21 * 3 + 12 + 6 + 6 + 2  # 152
HEAD_YAW_IDX = 144


def _lm_xyz(landmark) -> np.ndarray:
    return np.array([landmark.x, landmark.y, landmark.z], dtype=np.float32)


def _normalize_hand(hand_landmarks) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa 21 điểm theo cổ tay và trả kèm tọa độ gốc của cổ tay."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
    wrist = pts[0]
    rel = pts - wrist
    scale = float(max(np.linalg.norm(rel, axis=1).max(), 1e-6))
    return (rel / scale).astype(np.float32).flatten(), wrist


def _wrist_anchor(wrist: np.ndarray | None, sh_mid: np.ndarray, nose: np.ndarray, sh_w: float) -> np.ndarray:
    """Vị trí cổ tay tương đối so với trung điểm 2 vai và mũi (bắt chạm tai/ngực và quỹ đạo)."""
    if wrist is None:
        return np.zeros(6, dtype=np.float32)
    return np.concatenate([(wrist - sh_mid) / sh_w, (wrist - nose) / sh_w]).astype(np.float32)


def _head_orientation(pose_lms) -> np.ndarray:
    """Ước lượng hướng đầu (6 số): mũi lệch tâm tai (yaw/pitch) + hướng nối 2 mắt (roll/yaw)."""
    nose, l_eye, r_eye = _lm_xyz(pose_lms[0]), _lm_xyz(pose_lms[2]), _lm_xyz(pose_lms[5])
    l_ear, r_ear = _lm_xyz(pose_lms[7]), _lm_xyz(pose_lms[8])
    head_center = (l_ear + r_ear) * 0.5
    head_w = float(max(np.linalg.norm(l_ear - r_ear), 1e-6))
    nose_rel = (nose - head_center) / head_w
    eye_vec = l_eye - r_eye
    eye_dir = eye_vec / float(max(np.linalg.norm(eye_vec), 1e-6))
    return np.concatenate([nose_rel, eye_dir]).astype(np.float32)


class DynamicKeypointExtractor:
    """Trích xuất vector 152 chiều (dáng 2 tay + vị trí cổ tay + 2 khuỷu tay + hướng đầu + cờ)."""

    def __init__(
        self,
        hand_complexity: int = 1,
        pose_complexity: int = 0,
        min_det: float = 0.5,
        min_track: float = 0.35,
    ):
        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose
        self._mp_draw = mp.solutions.drawing_utils
        self.hands = self._mp_hands.Hands(
            max_num_hands=2,
            model_complexity=hand_complexity,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track,
        )
        self.pose = self._mp_pose.Pose(
            model_complexity=pose_complexity,
            min_detection_confidence=min_det,
            min_tracking_confidence=0.5,
        )

    def extract(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, object]:
        """Nhận 1 frame BGR -> trả về (vector 152 chiều float32, (hand_res, pose_res))."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        hand_res = self.hands.process(rgb)
        pose_res = self.pose.process(rgb)

        left_vec, l_wrist, has_l, best_l = np.zeros(63, dtype=np.float32), None, 0.0, -1.0
        right_vec, r_wrist, has_r, best_r = np.zeros(63, dtype=np.float32), None, 0.0, -1.0
        if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
            for hand_lms, info in zip(hand_res.multi_hand_landmarks, hand_res.multi_handedness):
                cls = info.classification[0]
                # Hands mặc định ảnh lật gương -> trên ảnh gốc cần đảo Left/Right cho khớp giải phẫu
                if cls.label == "Right" and cls.score > best_l:
                    left_vec, l_wrist = _normalize_hand(hand_lms)
                    has_l, best_l = 1.0, cls.score
                elif cls.label == "Left" and cls.score > best_r:
                    right_vec, r_wrist = _normalize_hand(hand_lms)
                    has_r, best_r = 1.0, cls.score

        if pose_res.pose_landmarks:
            plms = pose_res.pose_landmarks.landmark
            nose = _lm_xyz(plms[0])
            l_sh, r_sh = _lm_xyz(plms[11]), _lm_xyz(plms[12])
            sh_mid = (l_sh + r_sh) * 0.5
            sh_w = float(max(np.linalg.norm(l_sh - r_sh), 1e-6))
            l_anchor = _wrist_anchor(l_wrist, sh_mid, nose, sh_w)
            r_anchor = _wrist_anchor(r_wrist, sh_mid, nose, sh_w)
            elbow_vec = np.concatenate([
                (_lm_xyz(plms[13]) - sh_mid) / sh_w,
                (_lm_xyz(plms[14]) - sh_mid) / sh_w,
            ]).astype(np.float32)
            head_vec = _head_orientation(plms)
        else:
            l_anchor = np.zeros(6, dtype=np.float32)
            r_anchor = np.zeros(6, dtype=np.float32)
            elbow_vec = np.zeros(6, dtype=np.float32)
            head_vec = np.zeros(6, dtype=np.float32)

        flags = np.array([has_l, has_r], dtype=np.float32)
        vec = np.concatenate([left_vec, right_vec, l_anchor, r_anchor, elbow_vec, head_vec, flags]).astype(np.float32)
        return vec, (hand_res, pose_res)

    def draw(self, frame_bgr: np.ndarray, res: object) -> None:
        hand_res, pose_res = res
        if hand_res.multi_hand_landmarks:
            for hand_lms in hand_res.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(frame_bgr, hand_lms, self._mp_hands.HAND_CONNECTIONS)
        if pose_res.pose_landmarks:
            h, w = frame_bgr.shape[:2]
            plms = pose_res.pose_landmarks.landmark
            for a, b in ((11, 13), (12, 14), (13, 15), (14, 16)):
                if 0.0 <= plms[b].x <= 1.0 and 0.0 <= plms[b].y <= 1.0:
                    pa = (int(plms[a].x * w), int(plms[a].y * h))
                    pb = (int(plms[b].x * w), int(plms[b].y * h))
                    cv2.line(frame_bgr, pa, pb, (0, 200, 0), 2)
            for idx in HEAD_BODY_IDS:
                cv2.circle(frame_bgr, (int(plms[idx].x * w), int(plms[idx].y * h)), 4, (0, 255, 0), -1)

    def close(self) -> None:
        self.hands.close()
        self.pose.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kiểm tra trích xuất keypoint động (Hands + Pose)")
    parser.add_argument("--cam", type=int, default=0, help="Chỉ số camera (mặc định 0)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.cam)
    ext = DynamicKeypointExtractor()
    prev_t = time.perf_counter()
    fps = 0.0
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            vec, res = ext.extract(frame)
            ext.draw(frame, res)
            now = time.perf_counter()
            cur_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps = cur_fps if fps == 0.0 else (0.9 * fps + 0.1 * cur_fps)

            display = cv2.flip(frame, 1)
            msg = f"FPS: {fps:.1f} | Vec:{vec.shape} | L:{int(vec[-2])} R:{int(vec[-1])} | HeadYaw:{vec[HEAD_YAW_IDX]:+.2f}"
            cv2.putText(display, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("dynamic/extract.py (Hands+Pose) - Q/ESC de thoat", display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        ext.close()
        cap.release()
        cv2.destroyAllWindows()
