import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.config import load_config
from src.curve import append_history, curve_path, history_path, load_history, plot_history
from src.dataset import CaptchaDataset
from src.model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, cfg, path, val_acc, epoch):
    state = {
        "model_state": model.state_dict(),
        "arch": cfg["model"].get("arch", "v1"),
        "alphabet": cfg["model"]["alphabet"],
        "label_len": cfg["model"]["label_len"],
        "preprocessing": cfg["preprocessing"],
        "val_acc": val_acc,
        "epoch": epoch,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def decode_rows(indices, cfg):
    alphabet = cfg["model"]["alphabet"]
    return ["".join(alphabet[i] for i in row) for row in indices]


@torch.no_grad()
def evaluate_loader(model, loader, cfg, device, tta=False):
    """Trả về (char_accuracy, exact_accuracy)."""
    model.eval()
    total_chars = 0
    correct_chars = 0
    total_seq = 0
    correct_seq = 0
    for images, labels, _ in loader:
        images = images.to(device)
        if tta:
            from src.predict import _tta_logits

            indices = _tta_logits(model, images).argmax(dim=-1)
        else:
            indices = model.predict(images)
        seq_match = (indices == labels.to(device)).all(dim=1)
        char_match = (indices == labels.to(device)).sum().item()
        total_chars += indices.numel()
        correct_chars += char_match
        total_seq += seq_match.size(0)
        correct_seq += seq_match.sum().item()
    model.train()
    char_acc = correct_chars / total_chars if total_chars else 0.0
    exact_acc = correct_seq / total_seq if total_seq else 0.0
    return char_acc, exact_acc


def train(cfg, epochs=None, batch_size=None, lr=None, data_dir=None, config_path="config.yaml", resume=False, overfit=False):
    if isinstance(cfg, str):
        cfg = load_config(cfg)
    set_seed(cfg["training"]["seed"])
    device = get_device()

    train_cfg = cfg["training"]
    epochs = epochs or train_cfg["epochs"]
    batch_size = batch_size or train_cfg["batch_size"]
    lr = lr or train_cfg["lr"]
    overfit = overfit or train_cfg.get("overfit", False)
    if overfit:
        # Chế độ học thuộc: tắt dropout + augmentation, train toàn bộ ảnh,
        # chọn checkpoint theo exact accuracy trên tập train.
        cfg["model"]["dropout"] = 0.0
        print("OVERFIT MODE: dropout=0, augmentation=off, train trên toàn bộ train_dir")

    train_dir = data_dir or cfg["data"]["train_dir"]
    augment = False if overfit else cfg["preprocessing"].get("augmentation", False)
    dataset = CaptchaDataset(train_dir, cfg, augment=augment)
    val_dataset = CaptchaDataset(train_dir, cfg, augment=False)
    n = len(dataset)
    if overfit:
        train_idx = list(range(n))
        val_idx = list(range(n))
    else:
        n_val = max(1, int(n * train_cfg["val_split"]))
        indices = list(range(n))
        random.shuffle(indices)
        val_idx = list(indices[:n_val])
        train_idx = [i for i in indices if i not in set(val_idx)]

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(cfg).to(device)
    best_path = os.path.join(
        cfg["checkpoint"]["save_dir"], cfg["checkpoint"]["best_model_name"]
    )
    best_acc = -1.0
    best_exact = -1.0
    if resume and os.path.exists(best_path):
        state = torch.load(best_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state["model_state"], strict=False)
        if missing:
            print(
                f"Warm-start từ checkpoint: đã nạp các lớp khớp "
                f"(thiếu {len(missing)} tham số mới, bỏ qua {len(unexpected)} tham số cũ)"
            )
        else:
            best_acc = float(state.get("val_acc", -1.0))
            print(f"Tiếp tục từ checkpoint (char_acc={best_acc:.4f})")

    criterion = torch.nn.CrossEntropyLoss()
    use_ctc = cfg["model"].get("arch", "v1") == "crnn"
    if use_ctc:
        criterion = torch.nn.CTCLoss(
            blank=len(cfg["model"]["alphabet"]), zero_infinity=True
        )
        print("CTC MODE: CRNN + CTCLoss")
    if train_cfg.get("optimizer", "adam") == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=train_cfg["weight_decay"],
            amsgrad=True,
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=train_cfg["weight_decay"]
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    # Lịch sử huấn luyện -> vẽ đường cong. Resume thì nối tiếp epoch cũ.
    hist_path = history_path(cfg)
    curve_out = curve_path(cfg)
    history = load_history(hist_path) if resume else []
    if not resume and history:
        history = []
    epoch_offset = len(history)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            images, labels = images.to(device), labels.to(device)
            if use_ctc:
                log_probs = model(images)  # (T, B, C)
                input_lengths = torch.full(
                    (images.size(0),), log_probs.size(0), dtype=torch.long
                )
                target_lengths = torch.full(
                    (images.size(0),), labels.size(1), dtype=torch.long
                )
                loss = criterion(
                    log_probs, labels.reshape(-1), input_lengths, target_lengths
                )
            else:
                logits = model(images)
                logits = logits.permute(0, 2, 1)
                loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        avg_loss = total_loss / len(train_idx)
        char_acc, exact_acc = evaluate_loader(model, val_loader, cfg, device)
        scheduler.step(char_acc)

        print(
            f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} "
            f"char_acc={char_acc:.4f} exact_acc={exact_acc:.4f}"
        )
        history = append_history(
            hist_path,
            {
                "epoch": epoch_offset + epoch,
                "loss": avg_loss,
                "char_acc": char_acc,
                "exact_acc": exact_acc,
            },
        )
        plot_history(history, curve_out)

        if overfit:
            if exact_acc > best_exact:
                best_exact = exact_acc
                best_acc = char_acc
                save_checkpoint(model, cfg, best_path, char_acc, epoch_offset + epoch)
                print(f"  -> Lưu checkpoint tốt nhất (train exact_acc={exact_acc:.4f})")
        elif char_acc > best_acc:
            best_acc = char_acc
            save_checkpoint(model, cfg, best_path, char_acc, epoch)
            print(f"  -> Lưu checkpoint tốt nhất (char_acc={char_acc:.4f})")

    print(f"Hoàn tất huấn luyện. Char accuracy tốt nhất: {best_acc:.4f}")
    if overfit:
        print(f"Exact accuracy tốt nhất trên train: {best_exact:.4f}")
    print(f"File mô hình: {best_path}")
    plot_history(history, curve_out)
    print(f"Biểu đồ huấn luyện: {curve_out}")
    print(f"Lịch sử huấn luyện: {hist_path}")
    return best_acc