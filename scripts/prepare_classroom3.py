"""Tạo bộ dữ liệu ba lớp từ bộ SCB đã dựng, giữ nguyên cách chia tập."""
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(source, target):
    if target.exists():
        raise ValueError(f"{target} đã tồn tại..")
    if not source.is_dir():
        raise ValueError("Thiếu datasets/yolo. Chạy scripts/download_scb_dataset.py trước.")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "classroom3"
        for split in ("train", "val", "test"):
            images = staging / "images" / split
            labels = staging / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for image in sorted((source / "images" / split).iterdir()):
                if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                name = image.stem + ".txt"
                original = source / "labels" / split / name
                lines = original.read_text(encoding="utf-8-sig").splitlines()
                kept = [line for line in lines if line.strip() and line.split()[0] in {"0", "1", "2"}]
                if kept:
                    shutil.copy2(image, images / image.name)
                    (labels / name).write_text("\n".join(kept) + "\n", encoding="utf-8")
            if not any(images.iterdir()):
                raise ValueError(f"Tập {split} không có ảnh với nhãn 0, 1 hoặc 2.")
        staging.rename(target)


if __name__ == "__main__":
    try:
        prepare(ROOT / "datasets/yolo", ROOT / "datasets/classroom3")
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
    print("Đã tạo datasets/classroom3. Mở Huấn luyện để kiểm tra dữ liệu.")
