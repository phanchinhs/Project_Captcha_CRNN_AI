import os
import random
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import ensure_dirs, load_config


def split_data(config_path="config.yaml"):
    cfg = load_config(config_path)
    ensure_dirs(cfg)

    data = cfg["data"]
    raw_dir = data["raw_dir"]
    split_ratio = cfg["training"]["val_split"] / 2

    if not os.path.isdir(raw_dir):
        raise ValueError(f"Thư mục raw không tồn tại: {raw_dir}")

    files = [
        f
        for f in os.listdir(raw_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ]
    if not files:
        raise ValueError(f"Không có ảnh nào trong: {raw_dir}")

    random.seed(cfg["training"]["seed"])
    random.shuffle(files)
    n_val = max(1, int(len(files) * split_ratio))
    n_test = n_val

    val_files = files[:n_val]
    test_files = files[n_val:n_val + n_test]
    train_files = files[n_val + n_test:]

    for directory in (data["train_dir"], data["val_dir"], data["test_dir"]):
        os.makedirs(directory, exist_ok=True)
        for f in os.listdir(directory):
            os.remove(os.path.join(directory, f))

    for subset, dest in (
        (train_files, data["train_dir"]),
        (val_files, data["val_dir"]),
        (test_files, data["test_dir"]),
    ):
        for f in subset:
            shutil.copy(os.path.join(raw_dir, f), os.path.join(dest, f))

    print(
        f"Split xong: train={len(train_files)}, "
        f"val={len(val_files)}, test={len(test_files)}"
    )


if __name__ == "__main__":
    split_data()