from src.config import load_config


def get_alphabet(cfg=None):
    cfg = cfg or load_config()
    return cfg["model"]["alphabet"]


def decode_predictions(indices, cfg):
    alphabet = cfg["model"]["alphabet"]
    return ["".join(alphabet[i] for i in row) for row in indices]


def encode_label(label, cfg):
    alphabet = cfg["model"]["alphabet"]
    return [alphabet.index(ch) for ch in label]


def compute_accuracy(pred_labels, true_labels):
    if len(pred_labels) != len(true_labels):
        raise ValueError("Độ dài danh sách dự đoán và nhãn thật khác nhau.")
    if not true_labels:
        return 0.0
    correct = sum(p == t for p, t in zip(pred_labels, true_labels))
    return correct / len(true_labels)