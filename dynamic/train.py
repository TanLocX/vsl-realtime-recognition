import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from extract import HEAD_YAW_IDX

HEAD_DIM = 6
DEFAULT_NEGATABLE = ["muon"]
DEFAULT_REQUIRE_SHAKE = ["khong_hieu"]


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train model 2 nhánh: cử chỉ tay + lắc đầu (Conv1D + GRU)")
    parser.add_argument("--data", default=str(base / "dataset"), help="Thư mục gốc chứa clip .npy")
    parser.add_argument("--out", default=str(base / "model.keras"), help="Đường dẫn lưu model tay .keras")
    parser.add_argument("--epochs", type=int, default=60, help="Số epoch tối đa")
    parser.add_argument("--batch-size", type=int, default=16, help="Kích thước batch")
    parser.add_argument("--test-size", type=float, default=0.2, help="Tỉ lệ tập validation")
    parser.add_argument("--aug-copies", type=int, default=2, help="Số bản tăng cường sinh thêm cho mỗi clip train")
    parser.add_argument("--target-len", type=int, default=45, help="Độ dài chuẩn (số frame) đưa vào model")
    parser.add_argument("--head-label", default="khong", help="Tên lớp lắc đầu dùng để train nhánh đầu (head_model.keras)")
    parser.add_argument(
        "--negatable",
        default=",".join(DEFAULT_NEGATABLE),
        help="Danh sách nhãn được ghép phủ định khi lắc đầu, cách nhau bởi dấu phẩy",
    )
    parser.add_argument(
        "--require-shake",
        default=",".join(DEFAULT_REQUIRE_SHAKE),
        help="Danh sách nhãn có dáng tay riêng nhưng bắt buộc kèm lắc đầu mới chốt (vd: khong_hieu)",
    )
    return parser.parse_args()


def extract_hand_features(seq: np.ndarray) -> np.ndarray:
    """Cắt bỏ 6 chiều hướng đầu (144:150), giữ lại 146 chiều tay/cổ tay/khuỷu tay + cờ."""
    if seq.shape[-1] >= HEAD_YAW_IDX + HEAD_DIM + 2:
        return np.concatenate([seq[..., :HEAD_YAW_IDX], seq[..., HEAD_YAW_IDX + HEAD_DIM :]], axis=-1).astype(np.float32)
    return seq.astype(np.float32)


def extract_head_raw(seq: np.ndarray) -> np.ndarray:
    """Trích riêng 6 chiều hướng đầu (144:150)."""
    return seq[..., HEAD_YAW_IDX : HEAD_YAW_IDX + HEAD_DIM].astype(np.float32)


def add_head_velocity(head_seq: np.ndarray) -> np.ndarray:
    """Ghép thêm vận tốc theo thời gian của 6 chiều đầu -> 12 chiều."""
    vel = np.diff(head_seq, axis=-2, prepend=head_seq[..., :1, :])
    return np.concatenate([head_seq, vel], axis=-1).astype(np.float32)


def _resample_seq(seq: np.ndarray, new_len: int, keep_binary_tail: bool = True) -> np.ndarray:
    """Nội suy tuyến tính chuỗi (T, D) về độ dài new_len (vector hóa)."""
    T = len(seq)
    if T == new_len:
        return seq
    t = np.linspace(0.0, T - 1, new_len, dtype=np.float32)
    idx0 = np.floor(t).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, T - 1)
    w = (t - idx0)[:, None]
    out = ((1.0 - w) * seq[idx0] + w * seq[idx1]).astype(np.float32)
    if keep_binary_tail:
        out[:, -2:] = np.where(out[:, -2:] > 0.5, 1.0, 0.0)
    return out


def _fit_length(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Chuẩn hóa độ dài clip: đệm biên nếu ngắn hơn (giữ nguyên tốc độ thật), nén nếu dài hơn."""
    T = len(seq)
    if T == target_len:
        return seq
    if T < target_len:
        pad_l = (target_len - T) // 2
        pad_r = target_len - T - pad_l
        return np.vstack([np.repeat(seq[:1], pad_l, axis=0), seq, np.repeat(seq[-1:], pad_r, axis=0)]).astype(np.float32)
    return _resample_seq(seq, target_len, keep_binary_tail=True)


def load_dataset(
    data_dir: Path, target_len: int, head_label: str
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, int]:
    """Đọc clip (T, D), tách riêng lớp lắc đầu cho nhánh đầu và giữ các lớp tay cho nhánh tay."""
    if not data_dir.exists():
        raise SystemExit(f"Không tìm thấy thư mục dữ liệu: {data_dir}")

    X_list, y_list, labels = [], [], []
    head_pos_list = []
    feat_dim = None

    for cls_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        files = sorted(cls_dir.glob("*.npy"))
        if len(files) < 2:
            if files:
                print(f"  [CANH BAO] Bỏ qua '{cls_dir.name}' (chỉ có {len(files)} clip < 2, không đủ chia train/val)")
            continue

        clips = []
        for f in files:
            arr = np.load(f).astype(np.float32)
            if arr.ndim != 2:
                raise SystemExit(f"Clip không hợp lệ (cần 2D seq_len x feat_dim): {f} có shape {arr.shape}")
            if feat_dim is None:
                feat_dim = arr.shape[1]
            elif arr.shape[1] != feat_dim:
                raise SystemExit(f"Clip {f} có số chiều {arr.shape[1]} khác với chuẩn {feat_dim}")
            clips.append(_fit_length(arr, target_len))

        if cls_dir.name.lower() == head_label.lower():
            head_pos_list.extend(clips)
            print(f"  - {cls_dir.name}: {len(files)} clip [-> Nhánh ĐẦU]")
        else:
            idx = len(labels)
            labels.append(cls_dir.name)
            X_list.extend(clips)
            y_list.extend([idx] * len(clips))
            print(f"  - {cls_dir.name}: {len(files)} clip")

    if len(labels) < 2 or feat_dim is None:
        raise SystemExit("Cần ít nhất 2 lớp cử chỉ tay trong dynamic/dataset để train.")

    head_pos = (
        np.asarray(head_pos_list, dtype=np.float32)
        if head_pos_list
        else np.empty((0, target_len, feat_dim), dtype=np.float32)
    )
    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int64), labels, head_pos, feat_dim


def augment_clip(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tăng cường chuỗi: thay đổi tốc độ + dịch biên thời gian + nhiễu nhỏ (giữ nguyên cờ has_L/R)."""
    T, D = seq.shape
    speed = float(rng.uniform(0.85, 1.15))
    scaled_len = max(4, int(round(T / speed)))
    out = _resample_seq(seq, scaled_len)
    if scaled_len < T:
        out = _fit_length(out, T)
    elif scaled_len > T:
        start = (scaled_len - T) // 2
        out = out[start : start + T]

    shift = int(rng.integers(-2, 3))
    if shift > 0:
        out = np.vstack([np.repeat(out[:1], shift, axis=0), out[:-shift]])
    elif shift < 0:
        out = np.vstack([out[-shift:], np.repeat(out[-1:], -shift, axis=0)])

    noise = rng.normal(0.0, 0.015, size=(T, D - 2)).astype(np.float32)
    out[:, :-2] += noise
    out[:, -2:] = np.where(out[:, -2:] > 0.5, 1.0, 0.0)
    return out.astype(np.float32)


def augment_head_clip(head_seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tăng cường chuỗi 6 chiều đầu: tốc độ + dịch biên + lật trái/phải + nhiễu nhẹ."""
    T, _ = head_seq.shape
    speed = float(rng.uniform(0.85, 1.15))
    scaled_len = max(4, int(round(T / speed)))
    out = _resample_seq(head_seq, scaled_len, keep_binary_tail=False)
    if scaled_len < T:
        pad_l = (T - scaled_len) // 2
        pad_r = T - scaled_len - pad_l
        out = np.vstack([np.repeat(out[:1], pad_l, axis=0), out, np.repeat(out[-1:], pad_r, axis=0)])
    elif scaled_len > T:
        start = (scaled_len - T) // 2
        out = out[start : start + T]

    shift = int(rng.integers(-2, 3))
    if shift > 0:
        out = np.vstack([np.repeat(out[:1], shift, axis=0), out[:-shift]])
    elif shift < 0:
        out = np.vstack([out[-shift:], np.repeat(out[-1:], -shift, axis=0)])

    if rng.random() < 0.5:
        out[:, 0] *= -1.0
        out[:, 3] *= -1.0

    out += rng.normal(0.0, 0.008, size=out.shape).astype(np.float32)
    return out.astype(np.float32)


def build_model(seq_len: int, feat_dim: int, num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(seq_len, feat_dim))
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GRU(64)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_head_model(seq_len: int, head_feat_dim: int) -> keras.Model:
    """Model nhị phân nhẹ nhận diện lắc đầu trên (seq_len, 12)."""
    inputs = keras.Input(shape=(seq_len, head_feat_dim))
    x = layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.GRU(32)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _sample_head_negatives(
    X_hand_raw: np.ndarray, y_hand: np.ndarray, max_neg: int, rng: np.random.Generator
) -> np.ndarray:
    """Lấy mẫu âm tính (không lắc đầu) cân đối theo từng lớp tay & no_gesture."""
    classes = np.unique(y_hand)
    per_cls = max(1, max_neg // max(len(classes), 1))
    picked = []
    for c in classes:
        idxs = np.where(y_hand == c)[0]
        take = min(len(idxs), per_cls)
        chosen = rng.choice(idxs, size=take, replace=False)
        picked.append(X_hand_raw[chosen])
    return np.concatenate(picked, axis=0)


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)

    print(f"Đang đọc dữ liệu từ: {args.data}")
    X_hand_raw, y_hand, labels, head_pos_raw, raw_feat_dim = load_dataset(
        Path(args.data), args.target_len, args.head_label
    )

    # --- NHÁNH 1: CỬ CHỈ TAY (146 chiều, bỏ 6 chiều đầu) ---
    X_hand = extract_hand_features(X_hand_raw)
    seq_len, hand_dim = X_hand.shape[1], X_hand.shape[2]

    X_train, X_val, y_train, y_val = train_test_split(
        X_hand, y_hand, test_size=args.test_size, random_state=42, stratify=y_hand
    )
    if args.aug_copies > 0:
        aug_X = [augment_clip(clip, rng) for _ in range(args.aug_copies) for clip in X_train]
        aug_y = np.tile(y_train, args.aug_copies)
        X_train = np.concatenate([X_train, np.asarray(aug_X, dtype=np.float32)], axis=0)
        y_train = np.concatenate([y_train, aug_y], axis=0)

    print(f"\n[Nhánh 1 - Tay] Train: {len(X_train)} clip | Val: {len(X_val)} clip | Shape: ({seq_len}, {hand_dim})")
    model = build_model(seq_len, hand_dim, len(labels))
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n[Nhánh 1 - Tay] Val Accuracy: {acc:.4f} ({len(y_val)} clip)")
    print(classification_report(y_val, y_pred, target_names=labels, digits=3))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    # --- NHÁNH 2: LẮC ĐẦU (12 chiều = 6 hướng đầu + 6 vận tốc) ---
    require_shake_labels = [s.strip() for s in args.require_shake.split(",") if s.strip()]
    require_shake_set = {s.lower() for s in require_shake_labels}
    head_model_name = None
    head_feat_dim = 0
    if len(head_pos_raw) >= 2 and raw_feat_dim >= HEAD_YAW_IDX + HEAD_DIM + 2:
        pos_head = extract_head_raw(head_pos_raw)
        head_prefix = f"{args.head_label.lower()}_"
        exclude_neg_ids = {
            i for i, lb in enumerate(labels)
            if lb.lower().startswith(head_prefix) or lb.lower() in require_shake_set
        }
        keep_mask = (
            np.isin(y_hand, list(exclude_neg_ids), invert=True)
            if exclude_neg_ids
            else np.ones(len(y_hand), dtype=bool)
        )
        neg_raw = _sample_head_negatives(X_hand_raw[keep_mask], y_hand[keep_mask], len(pos_head) * 3, rng)
        neg_head = extract_head_raw(neg_raw)

        X_h_raw = np.concatenate([neg_head, pos_head], axis=0)
        y_h = np.concatenate([np.zeros(len(neg_head), dtype=np.int64), np.ones(len(pos_head), dtype=np.int64)])

        Xh_tr, Xh_val, yh_tr, yh_val = train_test_split(
            X_h_raw, y_h, test_size=args.test_size, random_state=42, stratify=y_h
        )
        if args.aug_copies > 0:
            aug_h = [augment_head_clip(c, rng) for _ in range(args.aug_copies) for c in Xh_tr]
            aug_yh = np.tile(yh_tr, args.aug_copies)
            Xh_tr = np.concatenate([Xh_tr, np.asarray(aug_h, dtype=np.float32)], axis=0)
            yh_tr = np.concatenate([yh_tr, aug_yh], axis=0)

        Xh_tr_feat = add_head_velocity(Xh_tr)
        Xh_val_feat = add_head_velocity(Xh_val)
        head_feat_dim = Xh_tr_feat.shape[2]

        n_pos = max(int((yh_tr == 1).sum()), 1)
        n_neg = int((yh_tr == 0).sum())
        class_weight = {0: 1.0, 1: float(n_neg / n_pos)}

        print(f"\n[Nhánh 2 - Đầu] Train: {len(Xh_tr_feat)} clip | Val: {len(Xh_val_feat)} clip | Shape: ({seq_len}, {head_feat_dim})")
        head_model = build_head_model(seq_len, head_feat_dim)
        head_callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        ]
        head_model.fit(
            Xh_tr_feat, yh_tr,
            validation_data=(Xh_val_feat, yh_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            class_weight=class_weight,
            callbacks=head_callbacks,
            verbose=1,
        )

        yh_pred = (head_model.predict(Xh_val_feat, verbose=0).reshape(-1) >= 0.5).astype(np.int64)
        h_acc = accuracy_score(yh_val, yh_pred)
        print(f"\n[Nhánh 2 - Đầu] Val Accuracy: {h_acc:.4f} ({len(yh_val)} clip)")
        print(classification_report(yh_val, yh_pred, target_names=["no_shake", "shake"], digits=3))

        head_model_name = "head_model.keras"
        head_model.save(out_path.with_name(head_model_name))
    else:
        print(f"\n[Nhánh 2 - Đầu] Bỏ qua (chưa có đủ clip cho nhãn '{args.head_label}').")

    negatable_labels = [s.strip() for s in args.negatable.split(",") if s.strip()]
    meta_path = out_path.with_name("meta.json")
    meta_data = {
        "labels": labels,
        "seq_len": seq_len,
        "feature_dim": hand_dim,
        "raw_feature_dim": raw_feat_dim,
        "head_model": head_model_name,
        "head_label": args.head_label,
        "head_feature_dim": head_feat_dim,
        "negatable_labels": negatable_labels,
        "require_shake_labels": require_shake_labels,
    }
    meta_path.write_text(json.dumps(meta_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu model tay: {out_path} | metadata: {meta_path}")
    if head_model_name:
        print(f"Đã lưu model đầu: {out_path.with_name(head_model_name)}")


if __name__ == "__main__":
    main()
