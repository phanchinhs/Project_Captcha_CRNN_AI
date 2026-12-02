# -*- coding: utf-8 -*-
"""Hugging Face Spaces / Gradio Live Web Demo for 5-Character Captcha Recognition (CRNN + BiLSTM + CTC Loss)."""

import os
import time
import cv2
import gradio as gr
import numpy as np
import torch

from src.config import load_config
from src.predict import _tta_logits, load_model
from src.preprocessing import preprocess_image
from src.train import decode_rows

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pt")
TEST_DIR = os.path.join(BASE_DIR, "data", "test")

CFG = load_config(CONFIG_PATH)
DEVICE = torch.device("cpu")
MODEL, CFG = load_model(MODEL_PATH, CFG)
MODEL.to(DEVICE)
MODEL.eval()


@torch.no_grad()
def recognize_captcha(rgb_image: np.ndarray, use_tta: bool = True):
    if rgb_image is None:
        return "—", "0.00%", None, "Vui lòng tải lên hoặc chọn một ảnh Captcha mẫu ở bên dưới."

    t0 = time.perf_counter()
    bgr_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    pre = preprocess_image(bgr_img, CFG)  # (H, W, 1) float32 in [0, 1]

    tensor = np.transpose(pre, (2, 0, 1))
    tensor = torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0).to(DEVICE)

    if use_tta and CFG["model"].get("arch") != "crnn":
        log_probs_or_logits = _tta_logits(MODEL, tensor)
        probs = torch.softmax(log_probs_or_logits, dim=-1)
        conf = float(probs.max(dim=-1).values.mean().item()) * 100.0
        indices = log_probs_or_logits.argmax(dim=-1).cpu().numpy()
        pred_text = decode_rows(indices, CFG)[0]
    else:
        # CRNN forward returns log_probs of shape (T, B, C)
        log_probs = MODEL(tensor)
        probs = log_probs.exp()  # (T, 1, 27)
        max_probs, max_idx = probs.squeeze(1).max(dim=-1)

        blank_idx = MODEL.blank
        char_confs = []
        collapsed = []
        prev = None
        for step_idx, cls_id in enumerate(max_idx.tolist()):
            if cls_id != prev and cls_id != blank_idx:
                collapsed.append(cls_id)
                char_confs.append(float(max_probs[step_idx].item()))
            prev = cls_id

        alphabet = CFG["model"]["alphabet"]
        pred_text = "".join(alphabet[i] for i in collapsed[: CFG["model"]["label_len"]])
        conf = (float(np.mean(char_confs)) * 100.0) if char_confs else 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    binary_vis = (pre[:, :, 0] * 255).clip(0, 255).astype(np.uint8)

    detail_md = (
        f"- **Chuỗi giải mã (Predicted):** `{pred_text}`\n"
        f"- **Độ tin cậy trung bình (Confidence):** `{conf:.2f}%`\n"
        f"- **Thời gian suy luận (CPU Latency):** `{elapsed_ms:.2f} ms` (~`{1000.0 / max(elapsed_ms, 0.1):.0f} FPS`)"
    )
    return pred_text, f"{conf:.2f}%", binary_vis, detail_md


def _collect_examples(limit: int = 8):
    if not os.path.isdir(TEST_DIR):
        return []
    files = sorted(
        os.path.join(TEST_DIR, f)
        for f in os.listdir(TEST_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    return [[p, True] for p in files[:limit]]


with gr.Blocks(title="Captcha OCR — CRNN + BiLSTM + CTC Loss") as demo:
    gr.Markdown(
        """
        # 🔐 Captcha Recognition Live Demo (CRNN + BiLSTM + CTC Loss)
        Nhận dạng & giải mã **Captcha chữ 5 ký tự** bị nhiễu gạch ngang xuyên tâm và phông chữ hạt chấm rời rạc bằng kiến trúc **VGG-style CNN + 2-Layer BiLSTM + CTC Loss** (`94.56% Char Accuracy`, `86.40% Exact Match`, `113 FPS` trên CPU).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="numpy", label="Ảnh Captcha đầu vào (Kéo-thả hoặc chọn mẫu bên dưới)")
            chk_tta = gr.Checkbox(value=True, label="Kích hoạt ổn định suy luận")
            btn_run = gr.Button("🚀 Giải mã Captcha", variant="primary")
        with gr.Column(scale=1):
            out_text = gr.Textbox(label="Kết quả giải mã (5 ký tự)")
            out_conf = gr.Textbox(label="Độ tin cậy (Confidence Score)")
            out_pre = gr.Image(type="numpy", label="Ảnh sau tiền xử lý nhị phân (T = 200)")
            out_info = gr.Markdown()

    btn_run.click(
        fn=recognize_captcha,
        inputs=[inp_img, chk_tta],
        outputs=[out_text, out_conf, out_pre, out_info],
    )
    inp_img.change(
        fn=recognize_captcha,
        inputs=[inp_img, chk_tta],
        outputs=[out_text, out_conf, out_pre, out_info],
    )

    examples = _collect_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[inp_img, chk_tta],
            outputs=[out_text, out_conf, out_pre, out_info],
            fn=recognize_captcha,
            label="📸 Bấm chọn nhanh ảnh Captcha thực tế từ tập Test (tên file là nhãn gốc):",
        )

if __name__ == "__main__":
    demo.launch()
