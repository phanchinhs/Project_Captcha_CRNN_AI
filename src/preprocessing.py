import os

import cv2
import numpy as np


def _longest_run_per_row(dark):
    """Độ dài vệt tối liên tục dài nhất của từng hàng (ảnh nhị phân bool)."""
    h, w = dark.shape
    best = np.zeros(h, dtype=np.int32)
    for r in range(h):
        row = dark[r].astype(np.int8)
        dif = np.diff(np.concatenate([[0], row, [0]]))
        starts = np.where(dif == 1)[0]
        ends = np.where(dif == -1)[0]
        if len(starts):
            best[r] = int((ends - starts).max())
    return best


def remove_strike_line(gray, thresh=200, min_length=40, neighbor_min=25, dot_max=12):
    """Xóa đường gạch ngang (strike-through) khỏi ảnh xám.

    - Tìm hàng có vệt tối liên tục dài nhất; nếu >= min_length thì đó là hàng
      chứa gạch ngang (chữ dạng chấm chỉ tạo vệt ngắn).
    - Xóa các vệt dài (>= dot_max) trên hàng đó và các hàng lân cận còn dính
      gạch (vệt >= neighbor_min), giữ lại các chấm chữ rời rạc.
    Trả về ảnh xám đã xóa gạch (vùng xóa tô trắng = 255).
    """
    dark = gray < thresh
    best = _longest_run_per_row(dark)
    peak_row = int(np.argmax(best))
    if best[peak_row] < min_length:
        return gray  # không thấy gạch ngang

    out = gray.copy()
    h = dark.shape[0]
    rows = [peak_row]
    for dr in (-2, -1, 1, 2):
        r = peak_row + dr
        if 0 <= r < h and best[r] >= neighbor_min:
            rows.append(r)
    for r in rows:
        row = dark[r].astype(np.int8)
        dif = np.diff(np.concatenate([[0], row, [0]]))
        starts = np.where(dif == 1)[0]
        ends = np.where(dif == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= dot_max:
                out[r, s:e] = 255
    return out


def preprocess_image(img, cfg):
    pre = cfg["preprocessing"]
    w, h = pre["image_width"], pre["image_height"]

    if pre.get("grayscale", True):
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if pre.get("remove_line", False) and len(img.shape) == 2:
        img = remove_strike_line(
            img,
            thresh=pre.get("binarize_threshold", 200),
            min_length=pre.get("line_min_length", 40),
        )

    method = pre.get("binarize_method", "none")
    thresh = pre.get("binarize_threshold", 0)
    binarized = False
    if method == "otsu":
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binarized = True
    elif method == "adaptive":
        img = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2
        )
        binarized = True
    elif thresh > 0:
        _, img = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)
        binarized = True
    if binarized and pre.get("invert", False):
        img = 255 - img

    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    if pre.get("grayscale", True):
        img = img[..., np.newaxis]
    return img


def image_paths_from_dir(directory):
    paths = []
    for root, _, files in os.walk(directory):
        for name in sorted(files):
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                paths.append(os.path.join(root, name))
    return sorted(paths)