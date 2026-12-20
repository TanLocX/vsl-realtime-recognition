import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from extract import KeypointExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thu thập mẫu cử chỉ tĩnh (1 frame -> vector 128 chiều)")
    parser.add_argument("label", nargs="?", default=None, help="Tên nhãn cử chỉ (vd: so_1, ok, no_gesture)")
    parser.add_argument("--samples", type=int, default=100, help="Số mẫu mới muốn thu trong lượt này")
    parser.add_argument("--interval", type=float, default=0.1, help="Khoảng nghỉ tối thiểu giữa 2 lần lưu (giây)")
    parser.add_argument("--out", default="dataset", help="Thư mục gốc lưu dữ liệu")
    parser.add_argument("--two-hands", action="store_true", help="Chỉ lưu khi bắt đủ cả 2 tay (dành cho cử chỉ 2 tay)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_label = args.label or input("Nhập tên cử chỉ (vd: ok, so_1, no_gesture): ")
    label = "_".join(raw_label.replace("/", "_").replace("\\", "_").strip().split())
    if not label:
        raise SystemExit("Tên cử chỉ không được để trống.")

    save_dir = Path(args.out) / label
    save_dir.mkdir(parents=True, exist_ok=True)
    next_idx = len(list(save_dir.glob("*.npy"))) + 1

    cap = cv2.VideoCapture(0)
    extractor = KeypointExtractor()
    recording = False
    saved_now = 0
    last_save = 0.0

    try:
        while cap.isOpened() and saved_now < args.samples:
            ok, frame = cap.read()
            if not ok:
                break

            vec, res = extractor.extract(frame)
            extractor.draw(frame, res)
            has_hand = ((vec[-2] > 0.5) and (vec[-1] > 0.5)) if args.two_hands else ((vec[-2] > 0.5) or (vec[-1] > 0.5))

            now = time.perf_counter()
            if recording and (now - last_save >= args.interval):
                if label.lower() == "no_gesture" or has_hand:
                    np.save(save_dir / f"{next_idx:04d}.npy", vec)
                    next_idx += 1
                    saved_now += 1
                    last_save = now

            display = cv2.flip(frame, 1)
            state_txt = "RECORDING" if recording else "PAUSED"
            color = (0, 0, 255) if recording else (0, 255, 255)
            total = next_idx - 1
            line1 = f"Label: {label} | +{saved_now}/{args.samples} (Total: {total}) | {state_txt}"
            mode_tag = " [2 TAY]" if args.two_hands else ""
            line2 = f"L:{int(vec[-2])} R:{int(vec[-1])}{mode_tag} | SPACE: Bat/Dung | Q: Thoat"
            cv2.putText(display, line1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(display, line2, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("collect.py - Thu du lieu tinh", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
                last_save = time.perf_counter()
            elif key in (ord("q"), 27):
                break
    finally:
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Đã lưu +{saved_now} mẫu (tổng {next_idx - 1}) tại: {save_dir}")


if __name__ == "__main__":
    main()
