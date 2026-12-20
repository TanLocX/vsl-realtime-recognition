import argparse
from collections import deque
import time
from pathlib import Path

import cv2
import joblib

from extract import KeypointExtractor
from online_decoder import OnlineGestureDecoder, split_probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nhận diện cử chỉ online (2 tầng + EMA + chốt 1 lần)")
    parser.add_argument("--model", default="model.joblib", help="Đường dẫn file model đã train")
    parser.add_argument("--det-threshold", type=float, default=0.60, help="Ngưỡng EMA bật Detector")
    parser.add_argument("--det-counter", type=int, default=5, help="Số frame nghỉ để đóng phiên")
    parser.add_argument("--early-threshold", type=float, default=0.45, help="Ngưỡng chốt sớm (cum_sum)")
    parser.add_argument("--final-threshold", type=float, default=0.30, help="Ngưỡng chốt muộn khi hạ tay")
    parser.add_argument("--cooldown", type=float, default=0.35, help="Thời gian khóa giữa 2 lần chốt (giây)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Không tìm thấy model: {model_path}. Hãy chạy train.py trước.")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    labels: list[str] = bundle["labels"]

    no_gesture_idx = next((i for i, lb in enumerate(labels) if lb.lower() == "no_gesture"), None)
    gesture_labels = [lb for i, lb in enumerate(labels) if i != no_gesture_idx]
    decoder = OnlineGestureDecoder(
        gesture_labels=gesture_labels,
        det_threshold=args.det_threshold,
        det_counter=args.det_counter,
        early_threshold=args.early_threshold,
        final_threshold=args.final_threshold,
        cooldown_sec=args.cooldown,
    )

    cap = cv2.VideoCapture(0)
    extractor = KeypointExtractor()
    prev_t = time.perf_counter()
    fps = 0.0
    last_event: tuple[str, str, float] | None = None
    history: deque[str] = deque(maxlen=5)

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            vec, res = extractor.extract(frame)
            extractor.draw(frame, res)
            has_hand = (vec[-2] > 0.5) or (vec[-1] > 0.5)

            if has_hand:
                probs = model.predict_proba(vec.reshape(1, -1))[0]
                det_prob, clf_probs = split_probs(probs, no_gesture_idx)
            else:
                det_prob, clf_probs = 0.0, None

            det_on = decoder.update_detector(det_prob)
            status = decoder.update_classifier(clf_probs if det_on else None)

            if status.event is not None:
                print(f"[{status.event_type}] Chot cu chi: {status.event} (score={status.best_score:.2f})")
                last_event = (status.event, status.event_type or "", time.monotonic())
                history.append(status.event)

            now = time.perf_counter()
            cur_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps = cur_fps if fps == 0.0 else (0.9 * fps + 0.1 * cur_fps)

            display = cv2.flip(frame, 1)
            state_txt = "ACTIVE" if status.active else "IDLE"
            state_color = (0, 255, 0) if status.active else (180, 180, 180)
            cv2.putText(
                display,
                f"FPS: {fps:.1f} | L:{int(vec[-2])} R:{int(vec[-1])} | {state_txt}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2,
            )
            cv2.putText(
                display,
                f"Det EMA: {status.det_ema:.2f} | Passive: {min(status.passive_count, args.det_counter)}/{args.det_counter}",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )
            ema_txt = f"{status.ema_label}:{status.ema_score:.2f}" if status.ema_label else "-"
            cum_txt = f"{status.best_label}:{status.best_score:.2f}" if status.best_label else "-"
            cv2.putText(
                display,
                f"Clf EMA: {ema_txt} | CumSum: {cum_txt}",
                (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
            )
            if last_event is not None:
                ev_name, ev_type, ev_t = last_event
                is_fresh = (time.monotonic() - ev_t) < 1.2
                ev_color = (0, 255, 0) if is_fresh else (200, 200, 200)
                cv2.putText(
                    display, f"Last [{ev_type}]: {ev_name}",
                    (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ev_color, 2,
                )
            if history:
                cv2.putText(
                    display, f"History: {' -> '.join(history)}",
                    (10, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 120), 1,
                )

            cv2.imshow("predict.py - R: reset | Q/ESC: thoat", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                decoder.reset()
                history.clear()
                last_event = None
    finally:
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
