"""Kiểm tra bộ dữ liệu dùng cho khu vực Huấn luyện."""
import base64
import io

from PIL import Image, ImageDraw, ImageOps
import yaml
from ultralytics.data.utils import IMG_FORMATS

from behavior_config import behavior_catalog

SPLITS = ("train", "val", "test")


def parse_box(line, classes):
    fields = line.split()
    if len(fields) != 5:
        raise ValueError("Cần ID lớp và 4 tọa độ YOLO.")
    if not fields[0].isascii() or not fields[0].isdecimal() or int(fields[0]) >= len(classes):
        raise ValueError(f"ID lớp phải từ 0 đến {len(classes) - 1}.")
    try:
        x, y, w, h = map(float, fields[1:])
    except ValueError:
        raise ValueError("Tọa độ phải là số.") from None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError("Tọa độ phải thuộc [0, 1] và kích thước phải dương.")
    return int(fields[0]), x, y, w, h


def thumbnail(image, boxes, classes):
    sample = ImageOps.exif_transpose(image).convert("RGB")
    sample.thumbnail((600, 360))
    draw = ImageDraw.Draw(sample)
    for cls, x, y, w, h in boxes:
        left, top = (x - w / 2) * sample.width, (y - h / 2) * sample.height
        color = ("#55eaca", "#ffb751", "#9ac5ff", "#ff91aa", "#c7a6ff", "#fff06a", "#acdf85", "#ffbb90")[cls % 8]
        draw.rectangle((left, top, left + w * sample.width, top + h * sample.height), outline=color, width=2)
        draw.text((max(0, left), max(0, top)), classes[cls]["name"], fill=color, stroke_width=1, stroke_fill="black")
    buf = io.BytesIO()
    sample.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def inspect_dataset(root):
    report = {"errors": [], "error_count": 0, "splits": {}, "warnings": []}

    def error(message):
        report["error_count"] += 1
        if len(report["errors"]) < 30:
            report["errors"].append(message)

    try:
        classes = behavior_catalog(root)
        report["classes"] = classes
        cfg = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        error(f"Không đọc được cấu hình hành vi hoặc bộ dữ liệu — {exc}")
        return report
    if not all(isinstance(cfg.get(key), str) for key in ("path", *SPLITS)):
        error("Cấu hình cần đường dẫn thư mục cho path, train, val và test.")
        return report
    dataset = root / cfg["path"]
    if not dataset.is_dir():
        error(f"Chưa có bộ dữ liệu tại {cfg['path']}.")
        return report
    for split in SPLITS:
        images = dataset / cfg[split]
        labels = dataset / "labels" / split
        row = {"images": 0, "counts": [0] * len(classes), "backgrounds": 0, "sample": None}
        report["splits"][split] = row
        if not images.is_dir() or not labels.is_dir():
            error(f"{split} thiếu thư mục ảnh hoặc nhãn.")
            continue
        remaining = set(path.relative_to(labels) for path in labels.rglob("*.txt"))
        seen = set()
        missing = 0
        for path in sorted(images.rglob("*")):
            if not path.is_file() or path.suffix[1:].lower() not in IMG_FORMATS:
                continue
            row["images"] += 1
            rel = path.relative_to(images)
            key = rel.with_suffix(".txt")
            if key in seen:
                error(f"{split}/{rel} trùng tên tệp nhãn.")
            seen.add(key)
            remaining.discard(key)
            boxes = []
            try:
                label = labels / key
                if label.is_file():
                    content = label.read_text(encoding="utf-8-sig")
                    for number, line in enumerate(content.splitlines(), 1):
                        if not line.strip():
                            continue
                        try:
                            box = parse_box(line, classes)
                        except ValueError as exc:
                            error(f"{split}/{key}, dòng {number} — {exc}")
                            continue
                        boxes.append(box)
                        row["counts"][box[0]] += 1
                    if not content.strip():
                        row["backgrounds"] += 1
                else:
                    missing += 1
                with Image.open(path) as image:
                    if min(image.size) < 10:
                        raise ValueError("Ảnh quá nhỏ.")
                    image.load()
                    if boxes and row["sample"] is None:
                        row["sample"] = {"name": str(rel), "image": thumbnail(image, boxes, classes)}
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                error(f"{split}/{rel} — {exc}")
        for orphan in sorted(remaining):
            error(f"{split}/{orphan} có nhãn nhưng thiếu ảnh.")
        if missing:
            report["warnings"].append(f"{split} có {missing} ảnh thiếu tệp nhãn. YOLO coi các ảnh này là ảnh nền.")
        if not row["images"] or not any(row["counts"]):
            error(f"{split} cần có ảnh và khung đã gán nhãn để huấn luyện hoặc đánh giá.")
        else:
            for idx, count in enumerate(row["counts"]):
                if not count:
                    message = f"{split} thiếu mẫu {classes[idx]['label']} ({classes[idx]['name']})."
                    if split == "train":
                        error(message)
                    else:
                        report["warnings"].append(message)
    return report
