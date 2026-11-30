import os

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.dataset import CaptchaDataset
from src.predict import load_model
from src.train import evaluate_loader, get_device


def evaluate(cfg=None, directory=None, model_path=None, config_path="config.yaml", tta=False):
    cfg = load_config(config_path if cfg is None else cfg)
    device = get_device()
    model_path = model_path or os.path.join(
        cfg["checkpoint"]["save_dir"], cfg["checkpoint"]["best_model_name"]
    )
    model, cfg = load_model(model_path, cfg)
    model.to(device)

    directory = directory or cfg["data"]["test_dir"]
    dataset = CaptchaDataset(directory, cfg)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    char_acc, exact_acc = evaluate_loader(model, loader, cfg, device, tta=tta)

    print(f"Độ chính xác ký tự (char accuracy): {char_acc:.4f}")
    print(f"Độ chính xác cả chuỗi (exact match): {exact_acc:.4f}")
    return {"char_acc": char_acc, "exact_acc": exact_acc}