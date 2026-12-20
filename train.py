import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train model phân loại cử chỉ tĩnh từ dataset/*.npy")
    parser.add_argument("--data", default="dataset", help="Thư mục gốc chứa dữ liệu")
    parser.add_argument("--out", default="model.joblib", help="Đường dẫn lưu model sau khi train")
    parser.add_argument("--test-size", type=float, default=0.2, help="Tỉ lệ tập validation")
    return parser.parse_args()


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Đọc toàn bộ file .npy theo từng thư mục nhãn."""
    if not data_dir.exists():
        raise SystemExit(f"Không tìm thấy thư mục dữ liệu: {data_dir}")

    X_list, y_list, labels = [], [], []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        files = sorted(class_dir.glob("*.npy"))
        if not files:
            continue
        idx = len(labels)
        labels.append(class_dir.name)
        for f in files:
            X_list.append(np.load(f))
            y_list.append(idx)
        print(f"  - {class_dir.name}: {len(files)} mẫu")

    if len(labels) < 2:
        raise SystemExit("Cần ít nhất 2 lớp cử chỉ (ví dụ: toi và no_gesture) để train.")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, labels


def main() -> None:
    args = parse_args()
    print(f"Đang đọc dữ liệu từ: {args.data}")
    X, y, labels = load_dataset(Path(args.data))

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300, random_state=42)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\nVal Accuracy: {acc:.4f} ({len(y_val)} mẫu)")
    print(classification_report(y_val, y_pred, target_names=labels, digits=3))

    joblib.dump({"model": model, "labels": labels}, args.out)
    print(f"Đã lưu model tại: {args.out}")


if __name__ == "__main__":
    main()
