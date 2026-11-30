import argparse
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config


def find_font(size):
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def random_noise_label(label_len, alphabet):
    return "".join(random.choice(alphabet) for _ in range(label_len))


def generate_synthetic_captcha(label, size=(160, 60), font_size=34):
    w, h = size
    img = Image.new("L", size, 255)
    draw = ImageDraw.Draw(img)
    font = find_font(font_size)

    char_w = w / len(label)
    for i, ch in enumerate(label):
        x = int(i * char_w + char_w * 0.2 * random.random())
        y = random.randint(2, h - font_size - 4)
        draw.text((x, y), ch, fill=random.randint(0, 90), font=font)

    for _ in range(random.randint(3, 8)):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        draw.line((x1, y1, x2, y2), fill=random.randint(0, 120), width=1)

    for _ in range(random.randint(100, 250)):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        draw.point((x, y), fill=random.randint(0, 150))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    arr = np.array(img)
    return arr


def main():
    p = argparse.ArgumentParser(description="Sinh captcha giả để thử pipeline")
    p.add_argument("-n", "--num", type=int, default=100)
    p.add_argument("-o", "--output", default="data/raw")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    os.makedirs(args.output, exist_ok=True)

    alphabet = cfg["model"]["alphabet"]
    label_len = cfg["model"]["label_len"]

    for i in range(args.num):
        label = random_noise_label(label_len, alphabet)
        arr = generate_synthetic_captcha(label)
        path = os.path.join(args.output, f"{label}.png")
        cv2.imwrite(path, arr)

    print(f"Đã sinh {args.num} ảnh captcha giả vào {args.output}")


if __name__ == "__main__":
    main()