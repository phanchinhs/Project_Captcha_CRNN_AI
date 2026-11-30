import os

import yaml


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg


def validate(cfg):
    alphabet = cfg["model"]["alphabet"]
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("model.alphabet chứa ký tự trùng lặp.")
    if not alphabet:
        raise ValueError("model.alphabet không được rỗng.")
    label_len = cfg["model"]["label_len"]
    if not isinstance(label_len, int) or label_len <= 0:
        raise ValueError("model.label_len phải là số nguyên dương.")


def ensure_dirs(cfg):
    for key in ("raw_dir", "train_dir", "val_dir", "test_dir"):
        os.makedirs(cfg["data"][key], exist_ok=True)
    os.makedirs(cfg["checkpoint"]["save_dir"], exist_ok=True)