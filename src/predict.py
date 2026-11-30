import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.config import load_config
from src.model import build_model
from src.preprocessing import preprocess_image
from src.train import decode_rows, get_device

TTA_SHIFTS = (-1, 0, 1)


@torch.no_grad()
def _tta_logits(model, tensor, shifts=TTA_SHIFTS):
    """Test-time augmentation: trung bình logits qua các bản dịch ngang ±1 px."""
    _, _, height, width = tensor.shape
    logits = []
    for dx in shifts:
        if dx >= 0:
            t = F.pad(tensor, (dx, 0, 0, 0), value=1.0)[:, :, :, :width]
        else:
            t = F.pad(tensor, (0, -dx, 0, 0), value=1.0)[:, :, :, -width:]
        logits.append(model(t))
    return torch.stack(logits).mean(0)


def load_model(model_path, cfg=None):
    state = torch.load(model_path, map_location="cpu")
    if cfg is None:
        cfg = {
            "model": {
                "alphabet": state["alphabet"],
                "label_len": state["label_len"],
            },
            "preprocessing": state["preprocessing"],
        }
    if "arch" in state:
        cfg["model"]["arch"] = state["arch"]
    model = build_model(cfg)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_image(model, cfg, img, device, tta=False):
    pre = preprocess_image(img, cfg)
    tensor = np.transpose(pre, (2, 0, 1))
    tensor = torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0).to(device)
    if tta:
        logits = _tta_logits(model, tensor)
        indices = logits.argmax(dim=-1).cpu().numpy()
    else:
        indices = model.predict(tensor).cpu().numpy()
    return decode_rows(indices, cfg)[0]


@torch.no_grad()
def predict_from_path(model, cfg, image_path, device, tta=False):
    img = cv2.imread(image_path)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {image_path}")
    return predict_image(model, cfg, img, device, tta=tta)


@torch.no_grad()
def predict_directory(model, cfg, directory, device, tta=False):
    results = {}
    for fname in sorted(os.listdir(directory)):
        full = os.path.join(directory, fname)
        if not os.path.isfile(full):
            continue
        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            continue
        label = os.path.splitext(fname)[0]
        try:
            pred = predict_from_path(model, cfg, full, device, tta=tta)
        except IOError:
            continue
        results[label] = pred
    return results


def predict_entry(image_path=None, directory=None, model_path=None, config_path="config.yaml", tta=False):
    cfg = load_config(config_path)
    device = get_device()
    model_path = model_path or os.path.join(
        cfg["checkpoint"]["save_dir"], cfg["checkpoint"]["best_model_name"]
    )
    model, cfg = load_model(model_path, cfg)
    model.to(device)

    if directory:
        results = predict_directory(model, cfg, directory, device, tta=tta)
        for label, pred in sorted(results.items()):
            print(f"{label}: {pred}")
        return results

    label = os.path.splitext(os.path.basename(image_path))[0]
    pred = predict_from_path(model, cfg, image_path, device, tta=tta)
    print(f"Ảnh: {image_path} -> Dự đoán: {pred}")
    return pred