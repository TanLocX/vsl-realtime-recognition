import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from extract import DynamicKeypointExtractor, HEAD_YAW_IDX


def parse_args() -> argparse.Namespace:
    default_out = str(Path(__file__).resolve().parent / "dataset")
    parser = argparse.ArgumentParser(description="Thu thập clip cử chỉ động (chuỗi seq_len x 152)")
    parser.add_argument("label", nargs="?", default=None, help="Tên nhãn cử chỉ (vd: xin_chao, chi, no_gesture)")
    parser.add_argument("--clips", type=int, default=30, help="Số clip mới muốn thu trong lượt này")
    parser.add_argument("--seq-len", type=int, default=45, help="Số frame mỗi clip (mặc định 45 ~ 1.6s)")
    parser.add_argument("--prep", type=float, default=1.5, help="Thời gian đếm ngược chuẩn bị giữa mỗi clip (giây)")
    parser.add_argument("--cam", type=int, default=0, help="Chỉ số camera (mặc định 0)")
    parser.add_argument("--out", default=default_out, help="Thư mục gốc lưu dữ liệu động")
    return parser.parse_args()


def _next_clip_index(save_dir: Path) -> int:
    """Tìm số thứ tự clip lớn nhất hiện có + 1 để tránh trùng tên khi xóa bớt."""
    max_idx = 0
    for f in save_dir.glob("clip_*.npy"):
        suffix = f.stem.removeprefix("clip_")
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return max_idx + 1


def main() -> None:
    args = parse_args()
    raw_label = args.label or input("Nhập tên cử chỉ động (vd: xin_chao, cam_on, chi, no_gesture): ")
    label = "_".join(raw_label.replace("/", "_").replace("\\", "_").strip().split())
    if not label:
        raise SystemExit("Tên cử chỉ không được để trống.")

    save_dir = Path(args.out) / label
    save_dir.mkdir(parents=True, exist_ok=True)
    next_idx = _next_clip_index(save_dir)

    cap = cv2.VideoCapture(args.cam)
    ext = DynamicKeypointExtractor()
    state = "PAUSED"  # PAUSED | PREP | RECORDING
    prep_start = 0.0
    clip_frames: list[np.ndarray] = []
    saved_now = 0
    last_saved_path: Path | None = None

    try:
        while cap.isOpened() and saved_now < args.clips:
            ok, frame = cap.read()
            if not ok:
                break

            vec, res = ext.extract(frame)
            ext.draw(frame, res)
            now = time.perf_counter()

            if state == "PREP":
                remain = args.prep - (now - prep_start)
                if remain <= 0.0:
                    state = "RECORDING"
                    clip_frames = []
                state_txt, color = f"CHUAN BI... {max(remain, 0.0):.1f}s", (0, 255, 255)
            elif state == "RECORDING":
                clip_frames.append(vec)
                if len(clip_frames) >= args.seq_len:
                    out_path = save_dir / f"clip_{next_idx:04d}.npy"
                    np.save(out_path, np.asarray(clip_frames, dtype=np.float32))
                    last_saved_path = out_path
                    next_idx += 1
                    saved_now += 1
                    clip_frames = []
                    state = "PREP" if saved_now < args.clips else "PAUSED"
                    prep_start = now
                state_txt, color = f"REC {len(clip_frames)}/{args.seq_len}", (0, 0, 255)
            else:
                state_txt, color = "PAUSED", (200, 200, 200)

            display = cv2.flip(frame, 1)
            total = len(list(save_dir.glob("clip_*.npy")))
            cv2.putText(display, f"Label: {label} | +{saved_now}/{args.clips} (Total: {total}) | {state_txt}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(display, f"L:{int(vec[-2])} R:{int(vec[-1])} | HeadYaw:{vec[HEAD_YAW_IDX]:+.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(display, "SPACE: Bat/Dung | R: Xoa clip vua luu | Q: Thoat",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cv2.imshow("dynamic/collect.py - Thu du lieu dong", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if state == "PAUSED":
                    state, prep_start = "PREP", time.perf_counter()
                else:
                    state, clip_frames = "PAUSED", []
            elif key in (ord("r"), ord("R")) and last_saved_path and last_saved_path.exists():
                last_saved_path.unlink()
                last_saved_path = None
                saved_now = max(0, saved_now - 1)
                state, prep_start, clip_frames = "PAUSED", 0.0, []
            elif key in (ord("q"), 27):
                break
    finally:
        ext.close()
        cap.release()
        cv2.destroyAllWindows()
        total = len(list(save_dir.glob("clip_*.npy")))
        print(f"Đã lưu +{saved_now} clip (tổng {total}) tại: {save_dir}")


if __name__ == "__main__":
    main()
