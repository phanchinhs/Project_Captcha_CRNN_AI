import os
import random
import sys
import time

import cv2
import numpy as np
import torch
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent

from src.config import load_config
from src.curve import append_history, curve_path, history_path, plot_history, save_history
from src.dataset import CaptchaDataset
from src.model import build_model
from src.predict import load_model, predict_from_path
from src.preprocessing import preprocess_image
from src.train import decode_rows, evaluate_loader, get_device, save_checkpoint, set_seed
from src.utils import compute_accuracy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UI_FILE = os.path.join(BASE_DIR, "ui", "main_window.ui")


DARK_STYLE = """
QMainWindow, QWidget { background-color: #1e1e2e; color: #cdd6f4; }
QTabWidget::pane { border: 1px solid #45475a; border-radius: 6px; background: #1e1e2e; }
QTabBar::tab { background: #313244; color: #cdd6f4; padding: 10px 22px;
               border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }
QTabBar::tab:selected { background: #585b70; }
QTabBar::tab:hover { background: #45475a; }

QPushButton {
    background: #89b4fa; color: #1e1e2e; border: none; border-radius: 6px;
    padding: 10px 20px; font-weight: bold; font-size: 13px;
}
QPushButton:hover { background: #74c7ec; }
QPushButton:pressed { background: #89dceb; }
QPushButton:disabled { background: #45475a; color: #6c7086; }

QLabel#resultLabel {
    font-size: 26px; font-weight: bold; color: #6c7086;
    padding: 10px; background: #313244; border-radius: 8px;
}

QFrame#dropArea {
    border: 2px dashed #45475a; border-radius: 12px; background: #181825;
}
QFrame#dropArea:hover { border-color: #89b4fa; }
QLabel#dropIcon { font-size: 40px; border: none; background: transparent; }
QLabel#dropHint { color: #6c7086; font-size: 13px; border: none; background: transparent; }

QLabel#imageLabel {
    background: #313244; border-radius: 8px; padding: 8px;
}

QLineEdit, QSpinBox, QDoubleSpinBox {
    background: #313244; color: #cdd6f4; border: 1px solid #45475a;
    border-radius: 4px; padding: 6px; font-size: 13px;
}

QProgressBar {
    border: 1px solid #45475a; border-radius: 6px; text-align: center;
    background: #313244; color: #cdd6f4; font-size: 12px; max-height: 24px;
}
QProgressBar::chunk { background: #a6e3a1; border-radius: 5px; }

QTextEdit#logText {
    background: #181825; color: #a6adc8; border: 1px solid #45475a;
    border-radius: 6px; font-family: Consolas, monospace; font-size: 12px;
}

QTreeWidget {
    background: #1e1e2e; color: #cdd6f4; border: 1px solid #45475a;
    border-radius: 6px; font-size: 12px;
}
QTreeWidget::item:selected { background: #45475a; }

QGroupBox {
    border: 1px solid #45475a; border-radius: 8px;
    margin-top: 14px; padding-top: 20px; font-weight: bold; color: #f9e2af;
}
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }

QMenuBar { background: #1e1e2e; }
QMenuBar::item:selected { background: #45475a; }
QStatusBar { background: #313244; }
"""


class TrainThread(QThread):
    epoch_done = pyqtSignal(int, float, float, float)
    log = pyqtSignal(str)

    def __init__(self, cfg, epochs, batch_size, lr, data_dir=None):
        super().__init__()
        self.cfg = cfg
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.data_dir = data_dir
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            cfg = self.cfg
            if cfg["model"].get("arch", "v1") == "crnn":
                self.log.emit("LỖI: tab Huấn luyện của GUI chỉ hỗ trợ CNN (v1/v2).")
                self.log.emit("CRNN hãy train bằng CLI: python main.py train (arch: crnn)")
                return
            set_seed(cfg["training"]["seed"])
            device = get_device()
            train_cfg = cfg["training"]
            epochs = self.epochs
            batch_size = self.batch_size

            train_dir = self.data_dir or cfg["data"]["train_dir"]
            augment = cfg["preprocessing"].get("augmentation", False)
            dataset = CaptchaDataset(train_dir, cfg, augment=augment)
            val_dataset = CaptchaDataset(train_dir, cfg, augment=False)
            n = len(dataset)
            n_val = max(1, int(n * train_cfg["val_split"]))
            indices = list(range(n))
            random.shuffle(indices)
            val_idx = list(indices[:n_val])
            train_idx = [i for i in indices if i not in set(val_idx)]

            from torch.utils.data import DataLoader, Subset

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
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=self.lr, weight_decay=train_cfg["weight_decay"]
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=3, factor=0.5
            )

            best_acc = -1.0
            best_path = os.path.join(
                cfg["checkpoint"]["save_dir"], cfg["checkpoint"]["best_model_name"]
            )

            self.log.emit(f"Starting training: {len(train_idx)} train / {n_val} val samples")
            self.log.emit(f"Epochs: {epochs}, Batch: {batch_size}, LR: {self.lr}")
            self.log.emit(f"Device: {device}")
            self.log.emit("-" * 50)

            for epoch in range(1, epochs + 1):
                if self._stop:
                    self.log.emit("Training stopped by user.")
                    break

                model.train()
                total_loss = 0.0
                t0 = time.time()

                for i, (images, labels, _) in enumerate(train_loader):
                    if self._stop:
                        break
                    images, labels = images.to(device), labels.to(device)
                    logits = model(images).permute(0, 2, 1)
                    loss = criterion(logits, labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * images.size(0)

                if self._stop:
                    break

                avg_loss = total_loss / len(train_idx)
                char_acc, exact_acc = evaluate_loader(model, val_loader, cfg, device)
                scheduler.step(char_acc)
                dt = time.time() - t0

                msg = (
                    f"Epoch {epoch}/{epochs}  loss={avg_loss:.4f}  "
                    f"char_acc={char_acc:.4f}  exact_acc={exact_acc:.4f}  ({dt:.1f}s)"
                )
                self.log.emit(msg)
                self.epoch_done.emit(epoch, avg_loss, char_acc, exact_acc)

                if char_acc > best_acc:
                    best_acc = char_acc
                    save_checkpoint(model, cfg, best_path, char_acc, epoch)
                    self.log.emit(f"  -> Saved best model (char_acc={char_acc:.4f})")

            self.log.emit("=" * 50)
            self.log.emit(f"Done. Best char_acc={best_acc:.4f}")

        except Exception as e:
            import traceback
            self.log.emit(f"ERROR: {traceback.format_exc()}")
        finally:
            self.epoch_done.emit(self.epochs, -1, -1, -1)


class CaptchaWindow(QtWidgets.QMainWindow):
    def __init__(self, model_path=None, config_path="config.yaml"):
        super().__init__()
        self.model_path = model_path
        self.config_path = config_path
        self.cfg = None
        self.model = None
        self.device = None
        self.image_path = None
        self.train_thread = None

        self._build_ui()
        self._connect_signals()
        self._initialize_recognizer()

    def _build_ui(self):
        from PyQt6 import uic

        if os.path.exists(UI_FILE):
            try:
                uic.loadUi(UI_FILE, self)
            except Exception:
                self._build_programmatic()
        else:
            self._build_programmatic()

        self.setWindowTitle("Captcha Recognition - CNN")
        self.setMinimumSize(820, 640)

    def _build_programmatic(self):
        self.tabWidget = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabWidget)

        self.dropArea = QtWidgets.QFrame()
        self.dropArea.setMinimumHeight(200)
        drop_layout = QtWidgets.QVBoxLayout(self.dropArea)
        drop_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.dropIcon = QtWidgets.QLabel("\U0001f4e5")
        self.dropIcon.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.dropHint = QtWidgets.QLabel("Kéo thả ảnh captcha vào đây hoặc dùng nút bên dưới")
        self.dropHint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self.dropIcon)
        drop_layout.addWidget(self.dropHint)

        self.btnSelect = QtWidgets.QPushButton("Chọn ảnh...")
        self.btnPredict = QtWidgets.QPushButton("Nhận dạng")
        self.btnPredict.setEnabled(False)
        self.btnBatch = QtWidgets.QPushButton("Chọn thư mục...")
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addWidget(self.btnSelect)
        btn_row.addWidget(self.btnPredict)
        btn_row.addWidget(self.btnBatch)
        btn_row.addStretch()

        self.imageLabel = QtWidgets.QLabel()
        self.imageLabel.setMinimumHeight(120)
        self.imageLabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.resultLabel = QtWidgets.QLabel("Chưa có kết quả")
        self.resultLabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        recog = QtWidgets.QWidget()
        recog_layout = QtWidgets.QVBoxLayout(recog)
        recog_layout.addWidget(self.dropArea)
        recog_layout.addLayout(btn_row)
        recog_layout.addWidget(self.imageLabel)
        recog_layout.addWidget(self.resultLabel)

        self.spinEpochs = QtWidgets.QSpinBox()
        self.spinEpochs.setRange(1, 500)
        self.spinEpochs.setValue(25)
        self.spinBatch = QtWidgets.QSpinBox()
        self.spinBatch.setRange(1, 256)
        self.spinBatch.setValue(32)
        self.spinBatch.setSingleStep(8)
        self.spinLr = QtWidgets.QDoubleSpinBox()
        self.spinLr.setDecimals(5)
        self.spinLr.setRange(0.00001, 1.0)
        self.spinLr.setValue(0.001)

        self.editDataDir = QtWidgets.QLineEdit()
        self.editDataDir.setReadOnly(True)
        self.editDataDir.setPlaceholderText(
            "Chọn thư mục chứa ảnh train (mặc định theo config)"
        )
        self.btnDataDir = QtWidgets.QPushButton("Chọn...")

        grp = QtWidgets.QGroupBox("Tham số huấn luyện")
        grid = QtWidgets.QGridLayout(grp)
        grid.addWidget(QtWidgets.QLabel("Epochs:"), 0, 0)
        grid.addWidget(self.spinEpochs, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Batch size:"), 1, 0)
        grid.addWidget(self.spinBatch, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Learning rate:"), 2, 0)
        grid.addWidget(self.spinLr, 2, 1)
        grid.addWidget(QtWidgets.QLabel("Thư mục dữ liệu:"), 3, 0)
        data_dir_row = QtWidgets.QHBoxLayout()
        data_dir_row.addWidget(self.editDataDir)
        data_dir_row.addWidget(self.btnDataDir)
        grid.addLayout(data_dir_row, 3, 1)
        grid.setColumnStretch(2, 1)

        self.progressBar = QtWidgets.QProgressBar()
        self.progressBar.setValue(0)
        self.btnTrainStart = QtWidgets.QPushButton("\u25b6 Bắt đầu huấn luyện")
        self.btnTrainStop = QtWidgets.QPushButton("\u23f9 Dừng lại")
        self.btnTrainStop.setEnabled(False)
        self.logText = QtWidgets.QTextEdit()
        self.logText.setMinimumHeight(180)
        self.logText.setReadOnly(True)
        self.btnClearLog = QtWidgets.QPushButton("Xóa log")

        train = QtWidgets.QWidget()
        train_layout = QtWidgets.QVBoxLayout(train)
        train_layout.addWidget(grp)
        train_layout.addWidget(self.progressBar)
        train_btns = QtWidgets.QHBoxLayout()
        train_btns.addWidget(self.btnTrainStart)
        train_btns.addWidget(self.btnTrainStop)
        train_layout.addLayout(train_btns)
        train_layout.addWidget(self.logText)
        train_layout.addWidget(self.btnClearLog)

        self.tabWidget.addTab(recog, "  Nhận dạng  ")
        self.tabWidget.addTab(train, "  Huấn luyện  ")

    def _connect_signals(self):
        self.dropArea.setAcceptDrops(True)
        self.dropArea.dragEnterEvent = self._drag_enter
        self.dropArea.dropEvent = self._drop_event

        self.btnSelect.clicked.connect(self.select_image)
        self.btnPredict.clicked.connect(self.predict)
        self.btnBatch.clicked.connect(self.select_folder)
        self.btnTrainStart.clicked.connect(self.start_training)
        self.btnTrainStop.clicked.connect(self.stop_training)
        self.btnClearLog.clicked.connect(self.logText.clear)
        self.btnDataDir.clicked.connect(self.select_data_dir)

    def _initialize_recognizer(self):
        try:
            self.cfg = load_config(self.config_path)
            if not getattr(self, "editDataDir", None) or not self.editDataDir.text():
                self.editDataDir.setText(self.cfg["data"]["train_dir"])
            model_path = self.model_path or os.path.join(
                self.cfg["checkpoint"]["save_dir"],
                self.cfg["checkpoint"]["best_model_name"],
            )
            if os.path.exists(model_path):
                self.device = get_device()
                self.model, self.cfg = load_model(model_path, self.cfg)
                self.model.to(self.device)
                self.resultLabel.setText("Model sẵn sàng")
            else:
                self.resultLabel.setText("Chưa có model huan luyen. Vao tab Huan luyen.")
                self.resultLabel.setProperty("class", "warn")
        except Exception as e:
            self.resultLabel.setText(f"Lỗi khởi tạo: {e}")

    def _drag_enter(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def _drop_event(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.set_image(path)

    def set_image(self, path):
        self.image_path = path
        pixmap = QtGui.QPixmap(path)
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                480, 200,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            self.imageLabel.setPixmap(scaled)
        self.resultLabel.setText("Đang nhận dạng...")
        self.btnPredict.setEnabled(True)

    def select_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Chọn ảnh captcha", "",
            "Ảnh captcha (*.png *.jpg *.jpeg *.bmp); Tất cả (*)",
        )
        if path:
            self.set_image(path)

    def select_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Chọn thư mục captcha")
        if folder:
            self.predict_folder(folder)

    def select_data_dir(self):
        initial = self.editDataDir.text().strip()
        if not initial and self.cfg is not None:
            initial = self.cfg["data"]["train_dir"]
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Chọn thư mục dữ liệu huấn luyện", initial
        )
        if folder:
            self.editDataDir.setText(folder)

    def predict(self):
        if not self.image_path:
            return
        if not self._ensure_model():
            return
        try:
            img = cv2.imread(self.image_path)
            if img is None:
                raise IOError("Không đọc được ảnh")
            pre = preprocess_image(img, self.cfg)
            tensor = np.transpose(pre, (2, 0, 1))
            tensor = torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0).to(self.device)
            alphabet = self.cfg["model"]["alphabet"]
            with torch.no_grad():
                if self.cfg["model"].get("arch", "v1") == "crnn":
                    # CRNN: greedy CTC decode + confidence = trung bình prob
                    # các ký tự được phát ra (bỏ blank/lặp)
                    indices = self.model.predict(tensor).cpu().numpy()
                    pred = decode_rows(indices, self.cfg)[0]
                    probs = self.model(tensor).exp().squeeze(1)  # (T, C)
                    path = probs.argmax(dim=-1).tolist()
                    blank = len(alphabet)
                    emitted, prev = [], None
                    for t, c in enumerate(path):
                        if c != prev and c != blank:
                            emitted.append(float(probs[t, c]))
                        prev = c
                    conf = sum(emitted) / len(emitted) if emitted else 0.0
                else:
                    logits = self.model(tensor)
                    probs = torch.softmax(logits, dim=-1)
                    top_conf, idx = probs.max(dim=-1)
                    conf = float(top_conf.squeeze(0).mean())
                    pred = "".join(alphabet[i] for i in idx.squeeze(0).cpu().numpy())
            color = "#a6e3a1" if conf > 0.6 else "#f9e2af"
            self.resultLabel.setText(f"{pred}    ({conf:.0%})")
            self.resultLabel.setStyleSheet(
                f"QLabel#resultLabel {{ font-size: 26px; font-weight: bold; color: {color}; "
                f"padding: 10px; background: #313244; border-radius: 8px; }}"
            )
        except Exception as e:
            self.resultLabel.setText(f"Lỗi: {e}")
            self.resultLabel.setStyleSheet(
                "QLabel#resultLabel { font-size: 16px; color: #f38ba8; padding: 10px; "
                "background: #313244; border-radius: 8px; }"
            )

    def predict_folder(self, folder):
        if not self._ensure_model():
            return
        files = [
            f for f in sorted(os.listdir(folder))
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ]
        if not files:
            QtWidgets.QMessageBox.warning(self, "Trống", "Thư mục không có ảnh nào.")
            return

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(f"Kết quả - {len(files)} ảnh")
        dialog.resize(560, 480)
        dlg_layout = QtWidgets.QVBoxLayout(dialog)

        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabels(["File", "Dự đoán"])
        tree.header().setDefaultSectionSize(220)
        dlg_layout.addWidget(tree)

        for f in files:
            try:
                pred = predict_from_path(
                    self.model, self.cfg, os.path.join(folder, f), self.device
                )
            except Exception:
                pred = "LỖI"
            tree.addTopLevelItem(QtWidgets.QTreeWidgetItem([f, pred]))

        btn = QtWidgets.QPushButton("Đóng")
        btn.clicked.connect(dialog.close)
        dlg_layout.addWidget(btn)
        dialog.exec()

    def _ensure_model(self):
        if self.model is not None:
            return True
        try:
            self._initialize_recognizer()
            return self.model is not None
        except Exception as e:
            self.resultLabel.setText(f"Lỗi load model: {e}")
            return False

    def start_training(self):
        if self.train_thread and self.train_thread.isRunning():
            return
        try:
            cfg = load_config(self.config_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Lỗi config", str(e))
            return

        epochs = self.spinEpochs.value()
        batch_size = self.spinBatch.value()
        lr = self.spinLr.value()
        data_dir = self.editDataDir.text().strip() or None

        self.train_thread = TrainThread(cfg, epochs, batch_size, lr, data_dir=data_dir)
        self.train_thread.log.connect(self.append_log)
        self.train_thread.epoch_done.connect(self.on_epoch_done)
        self.train_thread.start()

        # GUI train từ đầu -> reset lịch sử, vẽ lại đường cong sau mỗi epoch
        self._hist_path = history_path(cfg)
        self._curve_out = curve_path(cfg)
        save_history(self._hist_path, [])

        self.btnTrainStart.setEnabled(False)
        self.btnTrainStop.setEnabled(True)
        self.progressBar.setMaximum(epochs)
        self.progressBar.setValue(0)

    def stop_training(self):
        if self.train_thread:
            self.train_thread.stop()

    def append_log(self, msg):
        self.logText.append(msg)

    def on_epoch_done(self, epoch, loss, val_acc, exact_acc):
        if loss >= 0:
            self.progressBar.setValue(epoch)
            history = append_history(
                self._hist_path,
                {"epoch": epoch, "loss": loss, "char_acc": val_acc, "exact_acc": exact_acc},
            )
            plot_history(history, self._curve_out)
        else:
            self.btnTrainStart.setEnabled(True)
            self.btnTrainStop.setEnabled(False)
            self.append_log(f"Biểu đồ huấn luyện: {self._curve_out}")
            self._initialize_recognizer()


def run_gui(model_path=None, config_path="config.yaml"):
    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLE)
    window = CaptchaWindow(model_path, config_path)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()