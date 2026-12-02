---
title: Captcha OCR CRNN BiLSTM CTC
emoji: 🔐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: true
---

# 🔐 Captcha Recognition using CRNN + BiLSTM + CTC Loss

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![PyQt6](https://img.shields.io/badge/Desktop%20GUI-PyQt6-41CD52?logo=qt&logoColor=white)](https://pypi.org/project/PyQt6/)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Web%20Demo-FFD21E)](https://huggingface.co/spaces/phanchinhs/captcha-crnn-ocr)
[![Accuracy](https://img.shields.io/badge/Test%20Char%20Acc-94.56%25-brightgreen)](#4-kết-quả-thực-nghiệm)
[![Exact Match](https://img.shields.io/badge/Test%20Exact%20Match-86.40%25-blue)](#4-kết-quả-thực-nghiệm)

> 🌐 **Trải nghiệm Trực tiếp trên Trình duyệt (Hugging Face Spaces — Không cần cài đặt):**
> **[https://huggingface.co/spaces/phanchinhs/captcha-crnn-ocr](https://huggingface.co/spaces/phanchinhs/captcha-crnn-ocr)** *(Hỗ trợ kéo–thả ảnh Captcha bất kỳ hoặc bấm chọn ảnh mẫu từ tập Test để giải mã ngay trên trình duyệt).*

Hệ thống nhận dạng và giải mã **Captcha chữ 5 ký tự** tự động theo hướng tiếp cận học sâu đầu-cuối (**End-to-End Sequence Recognition**), kết hợp mạng tích chập **CNN (VGG-style)**, mạng hồi quy hai chiều **Bidirectional LSTM (BiLSTM)** và hàm mất mát **CTC (Connectionist Temporal Classification)**, đi kèm **Web Demo Gradio**, ứng dụng **Desktop PyQt6** đa luồng và công cụ dòng lệnh **CLI**.

---

## 1. Giao diện thực tế & Đường cong huấn luyện

| Nhận dạng kéo–thả kèm Độ tin cậy (PyQt6 Desktop) | Theo dõi Huấn luyện Đa luồng (`QThread`) |
| :---: | :---: |
| ![Nhận dạng Captcha](docs/screenshots/01_single_prediction_gui.png) | ![Theo dõi huấn luyện](docs/screenshots/02_training_monitor_gui.png) |

### 📈 Quá trình hội tụ mô hình (`models/training_curve.png`)
![Training Curve](models/training_curve.png)

---

## 2. Tổng quan bài toán & Thách thức kỹ thuật

* **Đầu vào:** Ảnh Captcha kích thước `160 × 60` pixel, gồm **5 ký tự chữ thường** (`a–z`, 26 lớp).
* **Đặc trưng gây nhiễu mạnh:**
  1. **Chữ dạng hạt chấm (Dotted Font):** Các nét chữ cấu thành từ các điểm chấm rời rạc thay vì nét liền, làm gãy các thuật toán tìm contour/cắt ký tự truyền thống.
  2. **Đường gạch ngang xuyên tâm (Strike-through Noise):** Đường nhiễu cắt ngang qua thân cả 5 ký tự ở vị trí ngẫu nhiên, nối dính các chữ cái liền kề.
  3. **Độ tương phản lệch:** Nền sáng chiếm `~98.5%` diện tích ảnh khiến phân ngưỡng tự động toàn cục Otsu dễ bị lệch ngưỡng.
* **Đầu ra:** Chuỗi văn bản 5 ký tự giải mã chính xác cùng chỉ số độ tin cậy (**Confidence Score**).

---

## 3. Sơ đồ Kiến trúc hệ thống & Luồng suy luận CRNN + CTC

```mermaid
flowchart LR
    Input["Ảnh RGB gốc\n(160 × 60 × 3)"]
    Pre["Tiền xử lý OpenCV\nGrayscale + Nhị phân T=200\n(1 × 60 × 160)"]
    CNN["VGG-Style CNN Backbone\n5 khối Conv2d + BN + ReLU\n(512 × 3 × 10)"]
    Pool["AdaptiveAvgPool2d((1, 10))\nChuỗi đặc trưng không gian\n(T=10, B, 512)"]
    LSTM["2-Layer BiLSTM\nNgữ cảnh thuận–nghịch\n(T=10, B, 512)"]
    FC["Linear(512 → 27) + LogSoftmax\n26 chữ a-z + 1 nhãn Blank"]
    Decode["Greedy CTC Decoding\nGộp lặp & Bỏ Blank\n(VD: 'a-blank-a-b-o-s' → 'aabos')"]

    Input --> Pre --> CNN --> Pool --> LSTM --> FC --> Decode
```

1. **Tiền xử lý (`src/preprocessing.py`):** Chuyển ảnh xám 1 kênh, phân ngưỡng nhị phân cố định tại `T = 200` tách hạt chấm chữ khỏi nền sáng, chuẩn hóa về `[0, 1]`.
2. **Trích xuất đặc trưng (5-Block CNN):** 4 khối đầu giảm chiều không gian qua `MaxPool2d(2×2)`, khối thứ 5 trích xuất `512` kênh đặc trưng, sau đó `AdaptiveAvgPool2d((1, 10))` ánh xạ chiều ngang bức ảnh thành chuỗi `T = 10` bước thời gian mà **không cần cắt lẻ từng ký tự**.
3. **Mô hình hóa chuỗi hai chiều (2-Layer BiLSTM):** Liên kết ngữ cảnh hai chiều trái – phải để suy luận chính xác các nét chữ bị đường gạch ngang đè khuất.
4. **Giải mã CTC (`blank = 26`):** Cho phép phân biệt hai ký tự giống nhau đứng cạnh nhau (ví dụ chuỗi `aabos` được phát ra dạng `a - blank - a - b - o - s`) với một ký tự kéo dài qua nhiều cột ảnh.

---

## 4. Kết quả thực nghiệm

Đánh giá độc lập trên tập kiểm thử **500 ảnh Captcha thực tế** (`data/test`) và tập **500 ảnh Captcha tổng hợp**:

| Mô hình | Tham số | Tập dữ liệu | Char Accuracy | Exact Match (Đúng cả 5 ký tự) | Tốc độ suy luận (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN v2 (Baseline 5-Head)** | 4.52M | Real Captcha | 55.40% | 4.60% (23/500) | 171 FPS (5.8 ms/ảnh) |
| **CNN v2 (`--overfit`)** | 4.52M | Real Captcha | 84.50% | 49.80% (249/500) | 171 FPS (5.8 ms/ảnh) |
| **CRNN + BiLSTM + CTC (Đề xuất)** | **4.74M** | **Real Captcha** | **94.56%** | **86.40% (432/500)** | **113 FPS (8.8 ms/ảnh)** |
| **CRNN + BiLSTM + CTC (Đề xuất)** | **4.74M** | **Synthetic** | **99.80%** | **99.20% (496/500)** | **113 FPS (8.8 ms/ảnh)** |

---

## 5. Cấu trúc thư mục

```text
Project_Captcha_CRNN_AI/
├── app.py                         # Ứng dụng Web Demo trực tuyến (Gradio / Hugging Face Spaces)
├── Dockerfile                     # Container đóng gói Web Demo chạy trên cổng 7860
├── requirements-hf.txt            # Gói phụ thuộc rút gọn (CPU-only) cho Cloud Demo
├── requirements.txt               # Gói phụ thuộc đầy đủ (bao gồm PyQt6 Desktop)
├── config.yaml                    # Cấu hình siêu tham số, đường dẫn & tiền xử lý
├── main.py                        # Điểm vào CLI & khởi chạy giao diện PyQt6
├── models/
│   ├── best_model.pt              # Trọng số mô hình CRNN + CTC đã huấn luyện tốt nhất
│   └── training_curve.png         # Biểu đồ Loss & Accuracy theo Epoch
├── data/test/                     # Tập ảnh kiểm thử thực tế
├── docs/screenshots/              # Ảnh chụp giao diện ứng dụng thực tế
└── src/
    ├── model_crnn.py              # Kiến trúc mạng CRNN + BiLSTM + Greedy CTC Decode
    ├── preprocessing.py           # Tiền xử lý ảnh nhị phân & Augmentation
    ├── train.py / evaluate.py     # Huấn luyện CTCLoss & đánh giá độ chính xác
    ├── predict.py                 # Suy luận đơn lẻ / hàng loạt & Test-Time Augmentation
    └── gui_qt.py                  # Giao diện Desktop PyQt6 đa luồng (QThread)
```

---

## 6. Cài đặt & Hướng dẫn sử dụng

### Chạy Web Demo trên trình duyệt (Gradio)
```bash
pip install -r requirements-hf.txt
python app.py
# Mở trình duyệt tại http://127.0.0.1:7860
```

### Chạy ứng dụng Desktop (PyQt6 GUI) & CLI
```bash
pip install -r requirements.txt

# 1. Mở giao diện Desktop PyQt6
python main.py gui

# 2. Đánh giá độ chính xác trên tập kiểm thử
python main.py evaluate -d data/test

# 3. Dự đoán 1 ảnh hoặc cả thư mục bằng CLI
python main.py predict -i data/test/aabos.png
```
