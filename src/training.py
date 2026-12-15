"""Kiểm tra bộ dữ liệu dùng cho khu vực Huấn luyện."""
import argparse
import base64
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import tempfile
import uuid

from PIL import Image, ImageDraw, ImageOps
import yaml
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import patches

from behavior_config import ROOT, behavior_catalog
from quality import SimilarityIndex, inspect_boxes

# Ultralytics có thể tự cài pi-heif khi gặp bất kỳ ảnh hỏng nào. Quét bằng Pillow gốc.
open_image = getattr(patches, "_image_open", Image.open)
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


@dataclass
class Sample:
    split: str
    name: Path
    image: Path | None
    label: Path | None
    boxes: list = field(default_factory=list)
    hashes: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    repeated: int = 0
    reference: int | None = None
    readable: bool = False

    @property
    def title(self):
        return f"{self.split}/{self.name.as_posix()}"

    def read(self, path):
        if path.is_symlink():
            raise ValueError(f"Không hỗ trợ liên kết tượng trưng ở {self.title}.")
        data = path.read_bytes()
        digest = hashlib.sha256(data).digest()
        if self.hashes.setdefault(path, digest) != digest:
            raise ValueError(f"{self.title} đã thay đổi. Hãy quét lại.")
        return data

    def review(self, index):
        return {"id": index, "name": self.title, "errors": self.errors, "notes": self.notes,
                "preview": self.readable, "reference": self.reference}


def summarize(samples, classes):
    rows = {s: {"images": 0, "counts": [0] * len(classes), "backgrounds": 0} for s in SPLITS}
    warnings, errors = [], []
    for item in samples:
        if item.image is None:
            continue
        row = rows[item.split]
        row["images"] += 1
        if item.label and not item.boxes and not item.errors:
            row["backgrounds"] += 1
        for cls, *_ in item.boxes:
            row["counts"][cls] += 1
    for split, row in rows.items():
        if not any(row["counts"]):
            errors.append(f"{split} cần có ảnh và khung đã gán nhãn để huấn luyện hoặc đánh giá.")
            continue
        for i, count in enumerate(row["counts"]):
            if count == 0:
                target = errors if split == "train" else warnings
                target.append(f"{split} thiếu mẫu {classes[i]['label']} ({classes[i]['name']}).")
    counts = rows["train"]["counts"]
    if any(counts):
        high = max(counts)
        low = min(c for c in counts if c)
        if high >= 5 * low:
            warnings.append(f"Train mất cân bằng giữa {classes[counts.index(high)]['label']} ({high} khung) "
                            f"và {classes[counts.index(low)]['label']} ({low} khung).")
    invalid = sum(bool(item.errors) for item in samples)
    return {"splits": rows, "warnings": warnings, "errors": errors, "invalid_items": invalid,
            "error_count": len(errors) + invalid}


class DatasetScan:
    def __init__(self, root):
        self.root = root
        self.id = uuid.uuid4().hex
        self.classes = behavior_catalog(root)
        self.cfg = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
        if not all(isinstance(self.cfg.get(k), str) and self.cfg[k] for k in ("path", *SPLITS)):
            raise ValueError("Cần đường dẫn thư mục cho path, train, val và test.")
        self.dataset = root / self.cfg["path"]
        if not self.dataset.is_dir():
            raise ValueError(f"Chưa có bộ dữ liệu tại {self.cfg['path']}.")
        self.items = []
        self.examples = {}
        self._scan()

    def inventory(self):
        for split in SPLITS:
            images = self.dataset / self.cfg[split]
            labels = self.dataset / "labels" / split
            for folder in (images, labels):
                if not folder.is_dir() or not folder.resolve().is_relative_to(self.dataset.resolve()):
                    raise ValueError(f"{split} thiếu thư mục ảnh hoặc nhãn hợp lệ.")
            paths = sorted(p.relative_to(images) for p in images.rglob("*")
                           if p.suffix[1:].lower() in IMG_FORMATS and p.is_file())
            keys = Counter(p.with_suffix(".txt") for p in paths)
            remaining = {p.relative_to(labels) for p in labels.rglob("*.txt") if p.is_file()}
            for name in paths:
                key = name.with_suffix(".txt")
                label = labels / key
                yield split, name, images / name, label if label.is_file() else None, keys[key] > 1
                remaining.discard(key)
            for key in sorted(remaining):
                yield split, key, None, labels / key, False

    def _scan(self):
        exact = {}
        similar = SimilarityIndex()
        for split, name, image, label, ambiguous in self.inventory():
            item = Sample(split, name, image, label)
            index = len(self.items)
            self.items.append(item)
            if ambiguous:
                item.errors.append("Nhiều ảnh dùng chung một tên tệp nhãn.")
            if not label:
                item.errors.append("Thiếu tệp nhãn. Nếu là ảnh nền, hãy tạo tệp .txt rỗng.")
            else:
                self._labels(item)
            if not image:
                item.errors.append("Có nhãn nhưng thiếu ảnh.")
                continue
            raw = item.read(image)
            try:
                with open_image(io.BytesIO(raw)) as picture:
                    if min(picture.size) < 10:
                        raise ValueError("Ảnh quá nhỏ.")
                    picture.load()
                    item.readable = True
                    if item.errors:
                        continue
                    if item.boxes and split not in self.examples:
                        self.examples[split] = {"name": str(name), "image": thumbnail(picture, item.boxes, self.classes)}
                    digest = item.hashes[image]
                    if digest in exact:
                        item.reference = exact[digest]
                        other = self.items[item.reference]
                        item.errors.append(f"Ảnh trùng chính xác với {other.title}.")
                        if set(item.boxes) != set(other.boxes):
                            item.errors.append("Hai bản có nhãn khác nhau, cần đối chiếu.")
                            other.notes["conflict"] = f"Nhãn khác với bản trùng {item.title}. Kiểm tra bản giữ lại."
                        continue
                    notes, match = similar.inspect(picture, index)
                    exact[digest] = index
                    item.notes.update(notes)
                    if match is not None:
                        item.reference = match
                        other = self.items[match]
                        item.notes["near"] = f"Ảnh gần trùng với {other.title}."
                        if other.split != split:
                            item.notes["leak"] = "Hai ảnh ở hai tập khác nhau, có nguy cơ rò rỉ dữ liệu."
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                item.readable = False
                item.errors.append(f"Ảnh không hợp lệ — {exc}")

    def _labels(self, item):
        try:
            content = item.read(item.label).decode("utf-8-sig")
        except UnicodeDecodeError:
            item.errors.append("Nhãn không phải UTF-8.")
            return
        seen = set()
        for number, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                continue
            try:
                box = parse_box(line, self.classes)
            except ValueError as exc:
                item.errors.append(f"Dòng {number} — {exc}")
                continue
            if box in seen:
                item.repeated += 1
            else:
                item.boxes.append(box)
                seen.add(box)
        if item.repeated:
            item.notes["repeat"] = f"Sẽ bỏ {item.repeated} dòng nhãn trùng."
        item.notes.update(inspect_boxes(item.boxes, self.classes))

    def report(self):
        report = summarize(self.items, self.classes)
        for split, example in self.examples.items():
            report["splits"][split]["sample"] = example
        issues = [item.review(i) for i, item in enumerate(self.items) if item.errors or item.notes]
        return dict(report, scan=self.id, classes=self.classes, issues=issues)

    def preview(self, index):
        item = self.items[index]
        if not item.readable:
            raise ValueError("Không có ảnh xem trước.")
        with open_image(io.BytesIO(item.read(item.image))) as picture:
            return thumbnail(picture, item.boxes, self.classes)

    def export(self, selected):
        """Chỉ công bố thư mục khi toàn bộ bản sao đã được ghi thành công."""
        if not isinstance(selected, list) or any(type(i) is not int or not 0 <= i < len(self.items)
                                                or not self.items[i].notes for i in selected):
            raise ValueError("Danh sách cách ly không hợp lệ.")
        current = yaml.safe_load((self.root / "configs/data.yaml").read_text(encoding="utf-8"))
        if current != self.cfg or behavior_catalog(self.root) != self.classes:
            raise ValueError("Cấu hình đã thay đổi. Hãy quét lại.")
        excluded = set(selected) | {i for i, item in enumerate(self.items) if item.errors}
        kept = [item for i, item in enumerate(self.items) if i not in excluded]
        after = summarize(kept, self.classes)
        before = summarize(self.items, self.classes)
        base = self.root / "datasets/cleaned"
        target = base / uuid.uuid4().hex[:12]
        relative = target.relative_to(self.root)
        if base.resolve().is_relative_to(self.dataset.resolve()):
            raise ValueError("Thư mục xuất nằm trong dữ liệu gốc. Hãy kiểm tra configs/data.yaml.")
        inventory = [(s, n, im, lb) for s, n, im, lb, _ in self.inventory()]
        if inventory != [(x.split, x.name, x.image, x.label) for x in self.items]:
            raise ValueError("Danh sách tệp đã thay đổi. Hãy quét lại.")
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            folder = Path(tmp) / "result"
            for part in ("clean", "quarantine"):
                for kind in ("images", "labels"):
                    for split in SPLITS:
                        (folder / part / kind / split).mkdir(parents=True)
            for i, item in enumerate(self.items):
                copy_sample(item, folder, i in excluded)
            cfg = {"path": (relative / "clean").as_posix(), "names": self.cfg["names"],
                   **{s: f"images/{s}" for s in SPLITS}}
            (folder / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            result = {"source": self.cfg["path"], "data": (relative / "data.yaml").as_posix(),
                      "report": (relative / "report.json").as_posix(), "classes": self.classes,
                      "before": before, "after": after, "quarantined": len(excluded),
                      "removed_rows": sum(x.repeated for x in kept)}
            changes = [dict(item.review(i), quarantined=i in excluded)
                       for i, item in enumerate(self.items) if item.errors or item.notes]
            (folder / "report.json").write_text(json.dumps(dict(result, issues=changes),
                                                          ensure_ascii=False, indent=2), encoding="utf-8")
            folder.rename(target)
        return dict(result, issues=changes)


def copy_sample(item, folder, quarantine):
    dest = folder / ("quarantine" if quarantine else "clean")
    if item.image:
        image = dest / "images" / item.split / item.name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(item.read(item.image))
    if item.label:
        label = dest / "labels" / item.split / item.name.with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        data = item.read(item.label)
        if not quarantine:
            data = "".join(" ".join(map(str, box)) + "\n" for box in item.boxes).encode()
        label.write_bytes(data)


def inspect_dataset(root):
    try:
        return DatasetScan(root).report()
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        return {"errors": [str(exc)], "error_count": 1, "splits": {}, "warnings": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Tạo bản sạch, chỉ cách ly các lỗi chắc chắn.")
    args = parser.parse_args()
    try:
        scan = DatasetScan(ROOT)
        report = scan.report()
        print(f"{len(report['issues'])} mục có lỗi hoặc cần xem lại, "
              f"trong đó {report['invalid_items']} mục sẽ tự động cách ly.")
        for split, row in report["splits"].items():
            print(f"{split}: {row['images']} ảnh, số khung theo ID lớp {row['counts']}")
        for detail in report["errors"] + report["warnings"]:
            print(detail)
        if args.export:
            result = scan.export([])
            print("Báo cáo:", result["report"])
            if result["after"]["errors"]:
                print(*result["after"]["errors"], sep="\n")
            else:
                print("python src/train.py --data", result["data"])
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc))
