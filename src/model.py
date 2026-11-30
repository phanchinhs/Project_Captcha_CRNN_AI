import torch
import torch.nn as nn


class CaptchaCNN(nn.Module):
    def __init__(self, alphabet_size, label_len=5, input_channels=1, image_width=160):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.label_len = label_len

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

        # Lấy width sau các phép MaxPool2d(2): w / 2**4 = w / 16
        pooled_width = image_width // 16

        # Giữ chiều rộng (thông tin vị trí ký tự),
        # chỉ pool theo chiều cao -> feature map: C x 1 x width
        self.avgpool = nn.AdaptiveAvgPool2d((1, pooled_width))
        flat = 256 * pooled_width

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(flat, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, label_len * alphabet_size),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        logits = self.classifier(x)
        return logits.view(x.size(0), self.label_len, self.alphabet_size)

    def predict(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=-1)


class CaptchaCNN2(nn.Module):
    """Bản nâng cấp: 5 khối tích chập (conv cuối 512 kênh, không pool thêm)
    + 2 lớp FC + 5 head phân loại riêng cho từng vị trí ký tự.

    Khối `features` (4 tầng đầu) giữ nguyên tên biến như CaptchaCNN để có thể
    warm-start từ checkpoint cũ theo shape khớp.
    """

    def __init__(self, alphabet_size, label_len=5, input_channels=1, image_width=160,
                 dropout=0.5):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.label_len = label_len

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

        # Khối thứ 5: mở rộng lên 512 kênh, không pool để giữ độ phân giải vị trí
        self.features2 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        pooled_width = image_width // 16
        self.avgpool = nn.AdaptiveAvgPool2d((1, pooled_width))
        flat = 512 * pooled_width

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
        )

        self.heads = nn.ModuleList(
            [nn.Linear(512, alphabet_size) for _ in range(label_len)]
        )

    def forward(self, x):
        x = self.features(x)
        x = self.features2(x)
        x = self.avgpool(x)
        x = self.fc(x)
        outs = torch.stack([head(x) for head in self.heads], dim=1)
        return outs

    def predict(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=-1)


def build_model(cfg):
    input_channels = 1 if cfg["preprocessing"]["grayscale"] else 3
    arch = cfg["model"].get("arch", "v1")
    if arch == "crnn":
        from src.model_crnn import build_crnn

        return build_crnn(cfg)
    if arch == "v2":
        return CaptchaCNN2(
            alphabet_size=len(cfg["model"]["alphabet"]),
            label_len=cfg["model"]["label_len"],
            input_channels=input_channels,
            image_width=cfg["preprocessing"]["image_width"],
            dropout=cfg["model"].get("dropout", 0.5),
        )
    return CaptchaCNN(
        alphabet_size=len(cfg["model"]["alphabet"]),
        label_len=cfg["model"]["label_len"],
        input_channels=input_channels,
        image_width=cfg["preprocessing"]["image_width"],
    )