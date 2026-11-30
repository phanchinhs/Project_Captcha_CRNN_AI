# -*- coding: utf-8 -*-
"""Lưu lịch sử huấn luyện (JSON) và vẽ đường cong loss/accuracy (PNG).

Dùng chung cho cả train CLI (src/train.py) và train bằng GUI (src/gui_qt.py).
"""

import json
import os


def history_path(cfg):
    return os.path.join(cfg["checkpoint"]["save_dir"], "training_history.json")


def curve_path(cfg):
    return os.path.join(cfg["checkpoint"]["save_dir"], "training_curve.png")


def load_history(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_history(path, history):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def append_history(path, record):
    """Thêm 1 epoch vào file JSON, trả về toàn bộ lịch sử."""
    history = load_history(path)
    history.append(record)
    save_history(path, history)
    return history


def plot_history(history, out_path):
    """Vẽ đường cong loss (trục trái) + char_acc/exact_acc (trục phải).

    Trả về đường dẫn file PNG, hoặc None nếu chưa có dữ liệu.
    """
    if not history:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]
    loss = [h.get("loss") for h in history]
    char_acc = [h.get("char_acc") for h in history]
    exact_acc = [h.get("exact_acc") for h in history]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="tab:red")
    ax1.plot(epochs, loss, "o-", color="tab:red", label="loss (train)")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Accuracy", color="tab:blue")
    ax2.plot(epochs, char_acc, "s-", color="tab:blue", label="char_acc (val)")
    if any(v is not None for v in exact_acc):
        xs = [e for e, v in zip(epochs, exact_acc) if v is not None]
        ys = [v for v in exact_acc if v is not None]
        ax2.plot(xs, ys, "^-", color="tab:green", label="exact_acc (val)")
    ax2.set_ylim(0, 1.0)
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    fig.suptitle("Duong cong huan luyen captcha")
    fig.tight_layout()
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
