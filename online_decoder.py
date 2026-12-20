from dataclasses import dataclass
import time

import numpy as np


@dataclass
class DecodeStatus:
    """Trạng thái từng frame của bộ giải mã cử chỉ 2 tầng."""

    active: bool
    det_ema: float
    passive_count: int
    active_index: int
    best_label: str
    best_score: float
    ema_label: str
    ema_score: float
    event: str | None
    event_type: str | None
    emitted_in_session: bool


def split_probs(probs: np.ndarray, no_gesture_idx: int | None) -> tuple[float, np.ndarray]:
    """Tách vector xác suất chung thành (det_prob có cử chỉ, clf_probs của các lớp cử chỉ)."""
    arr = np.asarray(probs, dtype=np.float32)
    if no_gesture_idx is None:
        return float(np.max(arr)) if arr.size else 0.0, arr

    p_no = float(arr[no_gesture_idx])
    det_prob = float(np.clip(1.0 - p_no, 0.0, 1.0))
    clf_raw = np.delete(arr, no_gesture_idx).astype(np.float32)
    clf_sum = float(clf_raw.sum())
    clf_probs = (clf_raw / clf_sum) if clf_sum > 1e-6 else np.zeros_like(clf_raw)
    return det_prob, clf_probs


class OnlineGestureDecoder:
    """Bộ giải mã 2 tầng (Detector + Classifier) với EMA và cơ chế chốt 1 lần/phiên."""

    def __init__(
        self,
        gesture_labels: list[str],
        det_alpha: float = 0.35,
        clf_alpha: float = 0.35,
        det_threshold: float = 0.60,
        det_counter: int = 5,
        early_threshold: float = 0.45,
        early_margin: float = 0.30,
        final_threshold: float = 0.30,
        weight_midpoint: float = 5.0,
        weight_slope: float = 0.4,
        cooldown_sec: float = 0.35,
    ):
        if not gesture_labels:
            raise ValueError("gesture_labels phải có ít nhất 1 nhãn cử chỉ.")
        self.gesture_labels = list(gesture_labels)
        self.det_alpha = det_alpha
        self.clf_alpha = clf_alpha
        self.det_threshold = det_threshold
        self.det_counter = det_counter
        self.early_threshold = early_threshold
        self.early_margin = early_margin
        self.final_threshold = final_threshold
        self.weight_midpoint = weight_midpoint
        self.weight_slope = weight_slope
        self.cooldown_sec = cooldown_sec
        self.reset()

    def reset(self) -> None:
        """Đặt lại toàn bộ trạng thái về IDLE."""
        n_classes = len(self.gesture_labels)
        self.det_ema = 0.0
        self.clf_ema = np.zeros(n_classes, dtype=np.float32)
        self.cum_sum = np.zeros(n_classes, dtype=np.float32)
        self.active = False
        self.active_index = 0
        self.passive_count = self.det_counter
        self.emitted_in_session = False
        self._last_det_on = False
        self._last_emit_time = -1e9

    def _weight(self, x: int) -> float:
        return float(1.0 / (1.0 + np.exp(-self.weight_slope * (x - self.weight_midpoint))))

    def _top_scores(self, scores: np.ndarray) -> tuple[int, float, float]:
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if len(scores) == 1:
            return best_idx, best_score, best_score
        second_idx = int(np.argsort(scores)[-2])
        second_score = float(scores[second_idx])
        return best_idx, best_score, best_score - second_score

    def update_detector(self, det_prob: float) -> bool:
        """Tầng 1: làm mượt EMA xác suất có cử chỉ và trả về công tắc bật/tắt tầng 2."""
        self.det_ema = self.det_alpha * float(det_prob) + (1.0 - self.det_alpha) * self.det_ema
        self._last_det_on = self.det_ema >= self.det_threshold
        return self._last_det_on

    def update_classifier(
        self, clf_probs: np.ndarray | None, now: float | None = None
    ) -> DecodeStatus:
        """Tầng 2: tích lũy điểm EMA có trọng số và chốt đúng 1 sự kiện mỗi phiên."""
        now = time.monotonic() if now is None else now

        if self._last_det_on and clf_probs is not None:
            self.passive_count = 0
            arr = np.asarray(clf_probs, dtype=np.float32)
            self.clf_ema = self.clf_alpha * arr + (1.0 - self.clf_alpha) * self.clf_ema
        else:
            self.passive_count += 1
            self.clf_ema = (1.0 - self.clf_alpha) * self.clf_ema

        prev_active = self.active
        if self._last_det_on:
            self.active = True
        elif self.passive_count >= self.det_counter:
            self.active = False

        event: str | None = None
        event_type: str | None = None
        can_emit = (not self.emitted_in_session) and (
            (now - self._last_emit_time) >= self.cooldown_sec
        )
        ema_idx, ema_score, _ = self._top_scores(self.clf_ema)

        if self.active:
            self.active_index += 1
            w = self._weight(self.active_index)
            self.cum_sum = (
                (self.cum_sum * (self.active_index - 1)) + (w * self.clf_ema)
            ) / self.active_index
            best_idx, best_score, margin = self._top_scores(self.cum_sum)
            if can_emit and best_score >= self.early_threshold and margin >= self.early_margin:
                event = self.gesture_labels[best_idx]
                event_type = "EARLY"
                self.emitted_in_session = True
                self._last_emit_time = now
        else:
            best_idx, best_score, _ = self._top_scores(self.cum_sum)
            if prev_active:
                if can_emit and best_score >= self.final_threshold:
                    event = self.gesture_labels[best_idx]
                    event_type = "LATE"
                    self._last_emit_time = now
                self.active_index = 0
                self.cum_sum.fill(0.0)
                self.clf_ema.fill(0.0)
                self.emitted_in_session = False

        return DecodeStatus(
            active=self.active,
            det_ema=float(self.det_ema),
            passive_count=self.passive_count,
            active_index=self.active_index,
            best_label=self.gesture_labels[best_idx] if best_score > 0.0 else "",
            best_score=best_score,
            ema_label=self.gesture_labels[ema_idx] if ema_score > 0.0 else "",
            ema_score=ema_score,
            event=event,
            event_type=event_type,
            emitted_in_session=self.emitted_in_session,
        )

    def update(
        self, det_prob: float, clf_probs: np.ndarray | None = None, now: float | None = None
    ) -> DecodeStatus:
        """Chạy trọn cả 2 tầng cho 1 frame."""
        det_on = self.update_detector(det_prob)
        return self.update_classifier(clf_probs if det_on else None, now=now)
