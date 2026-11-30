import argparse
import sys

from src.config import load_config
from src.evaluate import evaluate
from src.predict import predict_entry
from src.train import train
from scripts.split_data import split_data


def cmd_train(args):
    cfg = load_config(args.config)
    train(
        cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_dir=args.data_dir,
        resume=args.resume,
        overfit=args.overfit,
        config_path=args.config,
    )


def cmd_predict(args):
    if not args.image and not args.directory:
        print("Vui lòng truyền -i <ảnh> hoặc -d <thư mục>", file=sys.stderr)
        sys.exit(1)
    predict_entry(
        image_path=args.image,
        directory=args.directory,
        model_path=args.model,
        config_path=args.config,
        tta=args.tta,
    )


def cmd_evaluate(args):
    evaluate(directory=args.directory, model_path=args.model, config_path=args.config, tta=args.tta)


def cmd_split(args):
    split_data(args.config)


def cmd_gui(args):
    from src.gui_qt import run_gui

    run_gui(model_path=args.model, config_path=args.config)


def build_parser():
    p = argparse.ArgumentParser(prog="captcha", description="Nhận dạng captcha bằng CNN")
    p.add_argument("--config", default="config.yaml", help="Đường dẫn file config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Huấn luyện mô hình CNN")
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--batch-size", type=int, default=None)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--data-dir", default=None, help="Thư mục ảnh train (ghi đè train_dir trong config)")
    t.add_argument("--resume", action="store_true", help="Tiếp tục train từ checkpoint tốt nhất")
    t.add_argument("--overfit", action="store_true", help="Học thuộc toàn bộ train_dir (dropout=0, không augmentation, chọn checkpoint theo train exact)")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="Dự đoán 1 ảnh hoặc 1 thư mục")
    pr.add_argument("-i", "--image", default=None, help="Đường dẫn ảnh captcha")
    pr.add_argument("-d", "--directory", default=None, help="Thư mục nhiều ảnh")
    pr.add_argument("--model", default=None, help="Đường dẫn file mô hình (.pt)")
    pr.add_argument("--tta", action="store_true", help="Bật test-time augmentation (dịch ±1px)")
    pr.set_defaults(func=cmd_predict)

    e = sub.add_parser("evaluate", help="Đánh giá trên thư mục test")
    e.add_argument("-d", "--directory", default=None, help="Thư mục ảnh (mặc định: data/test)")
    e.add_argument("--model", default=None, help="Đường dẫn file mô hình (.pt)")
    e.add_argument("--tta", action="store_true", help="Bật test-time augmentation (dịch ±1px)")
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("split", help="Chia dữ liệu raw/ -> train/val/test")
    s.set_defaults(func=cmd_split)

    g = sub.add_parser("gui", help="Mở ứng dụng desktop nhận dạng captcha")
    g.add_argument("--model", default=None, help="Đường dẫn file mô hình (.pt)")
    g.set_defaults(func=cmd_gui)

    return p


def main():
    parser = build_parser()
    if len(sys.argv) == 1:
        print("Không có lệnh con -> mở ứng dụng desktop (gui).")
        print("Các lệnh có thể dùng: train, predict, evaluate, split, gui")
        run_gui_default(parser)
        return
    args = parser.parse_args()
    args.func(args)


def run_gui_default(parser):
    cmd_gui(parser.parse_args(["gui"]))


if __name__ == "__main__":
    main()