# 🔐 Captcha Recognition using CRNN + BiLSTM + CTC Loss

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white)](https://pypi.org/project/PyQt6/)
[![Accuracy](https://img.shields.io/badge/Test%20Char%20Acc-94.56%25-brightgreen)](#kết-quả-thực-nghiệm)
[![Exact Match](https://img.shields.io/badge/Test%20Exact%20Match-86.40%25-blue)](#kết-quả-thực-nghiệm)

Hệ thống nhận dạng và giải mã **Captcha chữ 5 ký tự** tự động theo hướng tiếp cận học sâu đầu-cuối (**End-to-End Sequence Recognition**), kết hợp mạng tích chập **CNN (VGG-style)**, mạng hồi quy hai chiều **Bidirectional LSTM (BiLSTM)** và hàm mất mát **CTC (Connectionist Temporal Classification)**, đi kèm ứng dụng giao diện **Desktop PyQt6** và công cụ dòng lệnh **CLI**.

---

## 📌 Tổng quan bài toán

* **Đầu vào:** Ảnh Captcha kích thước `160 × 60` pixel, gồm **5 ký tự chữ thường** (`a–z`, 26 lớp).
* **Đặc trưng thách thức:**
  1. **Chữ dạng hạt chấm (Dotted Font):** Các nét chữ cấu thành từ các điểm chấm rời rạc thay vì nét liền, phá vỡ các bộ dò biên truyền thống.
  2. **Đường gạch ngang xuyên tâm (Strike-through Noise):** Đường nhiễu cắt ngang qua thân cả 5 ký tự ở vị trí ngẫu nhiên, nối dính các chữ cái và làm biến dạng nét chữ.
  3. **Độ tương phản thấp:** Nền xám sáng (`210–250`) chiếm `~98.5%` diện tích ảnh, chữ xám đậm (`90–200`) khiến phân ngưỡng tự động toàn cục Otsu dễ bị lệch.
* **Đầu ra:** Chuỗi văn bản 5 ký tự giải mã chính xác cùng chỉ số độ tin cậy (**Confidence Score**).

---

## 🏗️ Kiến trúc mô hình CRNN + CTC

Thay vì cắt lẻ từng chữ cái, mô hình **CRNN** (`src/model_crnn.py`) xử lý toàn bộ bức ảnh dưới dạng chuỗi đặc trưng không gian – thời gian:

1. **Tiền xử lý (`src/preprocessing.py`):**
   * Chuyển ảnh màu RGB sang ảnh xám 1 kênh (**Grayscale**).
   * Phân ngưỡng nhị phân cố định tại ngưỡng tối ưu `T = 200` (**Fixed Binary Thresholding**), tách biệt hoàn toàn hạt chấm chữ khỏi nền sáng.
   * Chuẩn hóa kích thước về `160 × 60` và đưa dải giá trị pixel về `[0, 1]`.
2. **Khối trích xuất đặc trưng tích chập (VGG-style CNN Backbone):**
   * Gồm 5 khối `Conv2d (3×3) + BatchNorm2d + ReLU`.
   * 4 khối đầu áp dụng `MaxPool2d(2×2)`, khối thứ 5 giữ nguyên độ phân giải không gian (`512` kênh).
   * Tầng `AdaptiveAvgPool2d((1, 10))` gom chiều cao về `1` và chia chiều ngang thành chuỗi `T = 10` bước thời gian (`[10, B, 512]`).
3. **Khối mô hình hóa chuỗi ngữ cảnh (2-Layer Bidirectional LSTM):**
   * Gồm 2 lớp BiLSTM xếp chồng (`hidden_size = 256` mỗi chiều $\rightarrow$ `512` chiều hợp nhất, `dropout = 0.3`).
   * Liên kết ngữ cảnh hai chiều thuận – nghịch để bù đắp thông tin cho các ký tự bị đường gạch ngang đè mất nét.
4. **Tầng phiên mã và giải mã (CTC Projection & Greedy Decoding):**
   * Tầng `Linear(512 → 27)` + `LogSoftmax` ánh xạ về 26 chữ cái `a–z` và 1 nhãn trống (`blank = 26`).
   * Giải mã tham lam (**Greedy CTC Decoding**): lấy `argmax` theo từng bước thời gian, gộp ký tự trùng liên tiếp và loại bỏ `blank`.

---

## 📊 Kết quả thực nghiệm

Đánh giá độc lập trên tập kiểm thử **500 ảnh Captcha thực tế** (`data/test`) và tập **500 ảnh Captcha tổng hợp**:

| Mô hình | Tham số | Tập dữ liệu | Char Accuracy | Exact Match (Đúng cả 5 ký tự) | Tốc độ suy luận (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN v2 (Baseline 5-Head)** | 4.52M | Real Captcha | 55.40% | 4.60% (23/500) | 171 FPS (5.8 ms/ảnh) |
| **CNN v2 (`--overfit`)** | 4.52M | Real Captcha | 84.50% | 49.80% (249/500) | 171 FPS (5.8 ms/ảnh) |
| **CRNN + BiLSTM + CTC (Đề xuất)** | **4.74M** | **Real Captcha** | **94.56%** | **86.40% (432/500)** | **113 FPS (8.8 ms/ảnh)** |
| **CRNN + BiLSTM + CTC (Đề xuất)** | **4.74M** | **Synthetic** | **99.80%** | **99.20% (496/500)** | **113 FPS (8.8 ms/ảnh)** |

> **Nhận xét:** Chỉ với **+4.8%** số lượng tham số tăng thêm so với CNN v2, kiến trúc **CRNN + CTC** nâng độ chính xác giải mã toàn chuỗi từ **49.80%** lên **86.40%** (+36.6% tuyệt đối), vượt xa mức kỳ vọng độc lập lý thuyết $(0.9456)^5 = 75.58\%$ nhờ cơ chế học ngữ cảnh hai chiều của BiLSTM.

---

## 📂 Cấu trúc thư mục dự án

```text
Project_capcha/
├── config.yaml                      # Tệp cấu hình trung tâm (đường dẫn, tiền xử lý, mô hình, huấn luyện)
├── main.py                          # Điểm vào CLI điều phối: train | predict | evaluate | split | gui
├── requirements.txt                 # Danh sách thư viện phụ thuộc
├── README.md                        # Tài liệu hướng dẫn dự án
├── data/
│   ├── raw/                         # Thư mục đặt ảnh gốc chưa chia (nếu dùng lệnh split)
│   ├── train/                       # 5.000 ảnh Captcha huấn luyện (nhãn là tên tệp: <label>.png)
│   ├── val/                         # Thư mục validation tùy chọn (mặc định tự tách 10% từ train)
│   └── test/                        # 500 ảnh Captcha kiểm thử độc lập
├── models/
│   ├── best_model.pt                # Trọng số mô hình CRNN + CTC đã huấn luyện tốt nhất
│   └── training_curve.png           # Biểu đồ đường cong hội tụ Loss & Accuracy
├── scripts/
│   ├── split_data.py                # Chia dữ liệu từ data/raw sang train/val/test
│   └── generate_synthetic_data.py   # Sinh dữ liệu Captcha tổng hợp để kiểm thử đa miền
├── src/
│   ├── config.py                    # Đọc và kiểm tra tính hợp lệ của config.yaml
│   ├── preprocessing.py             # Pipeline tiền xử lý ảnh số (Grayscale, Threshold, Resize, Augmentation)
│   ├── dataset.py                   # Lớp CaptchaDataset nạp ảnh và tự động trích nhãn từ tên file
│   ├── model_crnn.py                # Kiến trúc mạng lai CRNN (CNN + BiLSTM + CTC Greedy Decode)
│   ├── model.py                     # Kiến trúc mạng đối sánh CNN đa nhánh (Baseline v2)
│   ├── train.py                     # Vòng lặp huấn luyện, AdamW, ReduceLROnPlateau, lưu checkpoint
│   ├── predict.py                   # Suy luận nhận dạng 1 ảnh lẻ hoặc hàng loạt ảnh trong thư mục
│   ├── evaluate.py                  # Đo đạc Character Accuracy và Exact Match Accuracy
│   ├── curve.py                     # Lưu lịch sử huấn luyện và xuất biểu đồ hội tụ
│   ├── gui_qt.py                    # Ứng dụng Desktop PyQt6 (Tab Nhận dạng & Tab Huấn luyện đa luồng)
│   └── utils.py                     # Các hàm tiện ích mã hóa / giải mã chuỗi ký tự
└── ui/
    └── main_window.ui               # Giao diện thiết kế Qt Designer
```

---

## ⚙️ Cài đặt môi trường

Yêu cầu **Python 3.10+**. Cài đặt các thư viện cần thiết bằng `pip`:

```bash
pip install -r requirements.txt
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Khởi chạy ứng dụng giao diện Desktop (PyQt6 GUI)

```bash
python main.py gui
# Hoặc chạy trực tiếp không cần tham số:
python main.py
```

* **Tab Nhận dạng:** Hỗ trợ **kéo – thả (Drag & Drop)** tệp ảnh trực tiếp vào khung hoặc bấm **"Chọn ảnh..."**, nhấn **"Nhận dạng"** để xem chuỗi giải mã và điểm tin cậy (**Confidence**). Hỗ trợ **"Chọn thư mục..."** để giải mã hàng loạt ảnh.
* **Tab Huấn luyện:** Cho phép tùy chỉnh `Epochs`, `Batch size`, `Learning rate` và theo dõi tiến trình huấn luyện thời gian thực trên luồng độc lập (`QThread`).

### 2. Đánh giá độ chính xác trên tập kiểm thử (Evaluate)

```bash
python main.py evaluate -d data/test
```

Kết quả đầu ra:
```text
Độ chính xác ký tự (char accuracy): 0.9456
Độ chính xác cả chuỗi (exact match): 0.8640
```

### 3. Nhận dạng ảnh đơn hoặc cả thư mục bằng dòng lệnh (Predict CLI)

```bash
# Dự đoán 1 ảnh Captcha bất kỳ
python main.py predict -i data/test/aabos.png

# Dự đoán toàn bộ ảnh trong một thư mục
python main.py predict -d data/test
```

### 4. Huấn luyện mô hình (Train CLI)

```bash
# Huấn luyện theo cấu hình chuẩn trong config.yaml
python main.py train

# Tùy chỉnh siêu tham số hoặc tiếp tục huấn luyện từ checkpoint
python main.py train --epochs 200 --batch-size 32 --lr 0.001 --resume
```

### 5. Sinh dữ liệu Captcha giả lập (Synthetic Generator)

```bash
python scripts/generate_synthetic_data.py -n 500 -o data/raw
python main.py split
```

---

## 👥 Nhóm tác giả thực hiện (Nhóm 20)

Đề tài Bài tập lớn học phần **Trí tuệ nhân tạo** — Khoa Công nghệ Thông tin, **Trường Đại học Công nghệ Đông Á (EAUT)**:

| STT | Mã sinh viên | Họ và tên | Nhiệm vụ chính |
| :-: | :---: | :--- | :--- |
| 1 | `20231042` | **Trịnh Phan Chính** | Thu thập dữ liệu, huấn luyện CRNN trên Colab GPU, tích hợp hệ thống |
| 2 | `20231261` | **Võ Bảo Châu** | Xây dựng pipeline tiền xử lý ảnh số và đánh giá thực nghiệm |
| 3 | `20231155` | **Ngô Hoàng Chiến** | Tổ chức phân chia dữ liệu và phát triển giao diện Desktop PyQt6 |
| 4 | `20231150` | **Bùi Hoài Nam** | Thiết kế kiến trúc CRNN + CTC và biên soạn báo cáo khoa học |
