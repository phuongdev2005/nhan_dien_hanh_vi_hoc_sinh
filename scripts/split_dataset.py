"""Chia dataset đã gán nhãn (định dạng YOLO) thành train/val/test.

Đầu vào:  datasets/raw/images/*.jpg  và  datasets/raw/labels/*.txt
Đầu ra:   datasets/yolo/{images,labels}/{train,val,test}

Ví dụ:
    python scripts/split_dataset.py --raw datasets/raw --out datasets/yolo
"""
import argparse
import random
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="datasets/raw")
    ap.add_argument("--out", default="datasets/yolo")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    images = sorted(p for p in (raw / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        raise SystemExit(f"Không tìm thấy ảnh trong {raw / 'images'}")

    random.seed(args.seed)
    train, rest = train_test_split(images, test_size=args.val + args.test, random_state=args.seed)
    val, test = train_test_split(rest, test_size=args.test / (args.val + args.test), random_state=args.seed)

    for split, files in {"train": train, "val": val, "test": test}.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, out / "images" / split / img.name)
            lbl = raw / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, out / "labels" / split / lbl.name)
        print(f"{split}: {len(files)} ảnh")


if __name__ == "__main__":
    main()
