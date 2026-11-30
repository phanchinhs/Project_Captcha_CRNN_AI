# -*- coding: utf-8 -*-
"""CRNN + CTC cho nhận dạng captcha (phase 3).

CNN trích đặc trưng theo chiều rộng -> BiLSTM đọc chuỗi -> CTC loss.
Tương thích với pipeline hiện có: predict() trả về indices (B, label_len)
nên evaluate/predict/GUI dùng được ngay.
"""

import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, alphabet_size, label_len=5, input_channels=1, image_width=160):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.label_len = label_len
        self.blank = alphabet_size  # class CTC blank = cuối cùng

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.features2 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        # Gộp chiều cao -> mỗi cột rộng là 1 bước thời gian (T = width/16)
        self.avgpool = nn.AdaptiveAvgPool2d((1, image_width // 16))

        self.lstm = nn.LSTM(
            512, 256, num_layers=2, bidirectional=True, batch_first=True
        )
        self.fc = nn.Linear(512, alphabet_size + 1)  # +1 cho CTC blank

    def forward(self, x):
        x = self.features(x)
        x = self.features2(x)
        x = self.avgpool(x).squeeze(2)  # (B, 512, T)
        x = x.transpose(1, 2)  # (B, T, 512)
        x, _ = self.lstm(x)  # (B, T, 512)
        x = self.fc(x)  # (B, T, C)
        return x.log_softmax(dim=-1).transpose(0, 1)  # (T, B, C) cho CTCLoss

    @torch.no_grad()
    def predict(self, x):
        """Greedy CTC decode: gộp lặp + bỏ blank, pad/cắt về label_len."""
        device = x.device
        log_probs = self.forward(x)  # (T, B, C)
        idx = log_probs.argmax(dim=-1).transpose(0, 1)  # (B, T)
        out = torch.zeros(x.size(0), self.label_len, dtype=torch.long, device=device)
        for i in range(x.size(0)):
            collapsed = []
            prev = None
            for c in idx[i].tolist():
                if c != prev and c != self.blank:
                    collapsed.append(c)
                prev = c
            collapsed = collapsed[: self.label_len]
            if collapsed:
                out[i, : len(collapsed)] = torch.tensor(
                    collapsed, dtype=torch.long, device=device
                )
        return out


def build_crnn(cfg):
    input_channels = 1 if cfg["preprocessing"]["grayscale"] else 3
    return CRNN(
        alphabet_size=len(cfg["model"]["alphabet"]),
        label_len=cfg["model"]["label_len"],
        input_channels=input_channels,
        image_width=cfg["preprocessing"]["image_width"],
    )
