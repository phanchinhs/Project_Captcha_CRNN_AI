import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import preprocess_image


class CaptchaDataset(Dataset):
    def __init__(self, image_dir, cfg, transform=None, augment=False):
        self.paths = []
        self.labels = []
        self.alphabet = cfg["model"]["alphabet"]
        self.label_len = cfg["model"]["label_len"]
        self.cfg = cfg
        self.transform = transform
        self.augment = augment

        for p in sorted(os.listdir(image_dir)):
            full = os.path.join(image_dir, p)
            if not os.path.isfile(full):
                continue
            if not p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            label = os.path.splitext(p)[0]
            if len(label) != self.label_len:
                continue
            if any(ch not in self.alphabet for ch in label):
                continue
            self.paths.append(full)
            self.labels.append(label)

        if not self.paths:
            raise ValueError(f"Không tìm thấy ảnh hợp lệ trong: {image_dir}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        if img is None:
            raise IOError(f"Không đọc được ảnh: {self.paths[idx]}")
        img = preprocess_image(img, self.cfg)
        if self.augment:
            img = self._augment(img)
        if self.transform is not None:
            img = self.transform(img)
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(np.ascontiguousarray(img))
        label_tensor = self.encode(self.labels[idx])
        return img, label_tensor, self.labels[idx]

    def _augment(self, img):
        """Dịch chuyển ngang/dọc nhẹ quanh ảnh nhị phân (nen trắng = 1.0)."""
        h, w = img.shape[0], img.shape[1]
        dx = int(np.random.randint(-4, 5))
        dy = int(np.random.randint(-1, 2))
        if dx == 0 and dy == 0:
            return img
        out = np.full_like(img, 1.0)
        sx, sy = max(dx, 0), max(dy, 0)
        ex, ey = min(w + dx, w), min(h + dy, h)
        out[sy:ey, sx:ex] = img[
            0 : h - abs(dy), 0 : w - abs(dx)
        ][:, :, :]
        return out

    def encode(self, label):
        indices = [self.alphabet.index(ch) for ch in label]
        return torch.tensor(indices, dtype=torch.long)

    def decode(self, indices):
        return "".join(self.alphabet[i] for i in indices)