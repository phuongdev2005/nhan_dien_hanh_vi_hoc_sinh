import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass, field
import hashlib
from http.client import HTTPException
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import sys
import tempfile
import uuid
from zipfile import BadZipFile, ZipFile

from PIL import Image
import yaml

from build_scb_dataset import SUBSET_MAP
from dataset_sources import sources
from download_scb_dataset import ROOT

sys.path.insert(0, str(ROOT / "src"))
from behavior_config import behavior_catalog
from training import SPLITS, open_image, parse_box

SCB = {
    "handrise_read_write.zip": "SCB5-Handrise-Read-write-2024-9-17",
    "bow_turn_head.zip": "SCB5-Turn-Bow-Head-2024-9-17",
    "discuss.zip": "SCB5-Discuss-2024-9-17",
}
# Tên thay thế trong ZIP YOLO. Nhãn đồ vật như "phone" không phải là hành vi.
ALIASES = {"lookingattheboard": "looking_front", "lookingupfront": "looking_front",
           "raisinghand": "raising_hand", "drowsysleeping": "sleeping"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    source: str
    path: str
    boxes: set = field(default_factory=set)
    origins: list = field(default_factory=list)
    splits: set = field(default_factory=set)


def local_classes(source, archive, ids):
    files = [p for p in archive.namelist() if PurePosixPath(p).name == "data.yaml" and "__MACOSX" not in p]
    if len(files) != 1:
        raise ValueError(f"{source}: cần đúng một data.yaml trong ZIP YOLO.")
    cfg = yaml.safe_load(archive.read(files[0]).decode("utf-8-sig"))
    names = cfg.get("names") if isinstance(cfg, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not all(str(k).isdecimal() and isinstance(v, str) for k, v in names.items()):
        raise ValueError(f"{source}: names trong data.yaml không hợp lệ.")
    classes = {int(k): v for k, v in names.items()}
    if set(classes) != set(range(len(names))):
        raise ValueError(f"{source}: ID nguồn phải liên tiếp từ 0.")
    known = {name.replace("_", ""): name for name in ids}
    known.update(ALIASES)
    mapping = {k: known.get(re.sub(r"[ _-]+", "", v.strip().lower())) for k, v in classes.items()}
    if not any(mapping.values()):
        raise ValueError(f"{source}: không có tên lớp nào khớp với dự án. Nhãn nguồn: {classes}")
    return classes, mapping


def image_pairs(source, archive):
    # Đọc trực tiếp trong ZIP. Không giải nén đường dẫn do bên ngoài cung cấp.
    files = set(archive.namelist())
    for path in sorted(files):
        p = PurePosixPath(path)
        if "__MACOSX" in p.parts or p.name.startswith(".") or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if source in SCB and SCB[source] not in p.parts:
            continue
        if "images" not in p.parts:
            continue
        idx = len(p.parts) - 1 - p.parts[::-1].index("images")
        label = PurePosixPath(*p.parts[:idx], "labels", *p.parts[idx + 1:]).with_suffix(".txt")
        split = None
        if source not in SCB:
            # Chấp nhận cả train/images và images/train.
            for part in (p.parts[idx - 1] if idx else "", p.parts[idx + 1]):
                if part in ("train", "val", "valid", "test"):
                    split = "val" if part == "valid" else part
                    break
            if not split:
                raise ValueError(f"{source}: không xác định được tập của {path}.")
        yield path, str(label) if str(label) in files else None, split


def collect(source, archive, ids, samples):
    if source in SCB:
        mapping = SUBSET_MAP[SCB[source]]
        classes = mapping
    else:
        classes, mapping = local_classes(source, archive, ids)
    counts, ignored, problems = Counter(), Counter(), Counter()
    used = 0
    for path, label, split in image_pairs(source, archive):
        if not label:
            problems["missing_label"] += 1
            continue
        boxes = set()
        for line in archive.read(label).decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                cls, *coords = parse_box(line, classes)
            except ValueError:
                problems["invalid_boxes"] += 1
                continue
            target = mapping[cls]
            if target is None:
                ignored[classes[cls]] += 1
                continue
            boxes.add((ids[target], *coords))
        if not boxes:
            problems["no_mapped_boxes"] += 1
            continue
        raw = archive.read(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in samples:
            try:
                with open_image(io.BytesIO(raw)) as image:
                    if min(image.size) < 10:
                        raise ValueError("Ảnh quá nhỏ")
                    image.load()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                problems["invalid_images"] += 1
                continue
            samples[digest] = Sample(source, path)
        sample = samples[digest]
        sample.origins.append((source, path))
        sample.boxes.update(boxes)
        if split:
            sample.splits.add(split)
        used += 1
        counts.update(box[0] for box in boxes)
    if not used:
        raise ValueError(f"{source}: không có ảnh và nhãn hợp lệ. Kiểm tra cấu trúc ZIP và bảng nhãn.")
    return {"images": used, "classes": [classes[i] for i in range(len(classes))],
            "mapping": [mapping[i] for i in range(len(mapping))], "ignored_boxes": dict(ignored),
            "problems": dict(problems), "boxes": {name: counts[i] for name, i in ids.items()}}


def assign_splits(samples):
    # Giữ cách chia tập trong các ZIP bổ sung. Với ảnh trùng, giữ một bản duy nhất.
    result = {h: next(s for s in SPLITS if s in item.splits)
              for h, item in samples.items() if item.splits}
    scb = sorted(set(samples) - set(result))
    random.Random(42).shuffle(scb)
    train = int(len(scb) * .70)
    val = train + int(len(scb) * .15)
    for i, digest in enumerate(scb):
        result[digest] = "train" if i < train else ("val" if i < val else "test")
    return result


def write_dataset(folder, archives, samples, ids, report):
    splits = assign_splits(samples)
    counts = {s: Counter() for s in SPLITS}
    for digest, item in samples.items():
        counts[splits[digest]].update(box[0] for box in item.boxes)
    report["boxes_per_split"] = {s: {name: counts[s][i] for name, i in ids.items()} for s in SPLITS}
    report["images_per_split"] = dict(Counter(splits.values()))
    report["merged_duplicates"] = sum(len(item.origins) - 1 for item in samples.values())
    report["split_conflicts"] = sum(len(item.splits) > 1 for item in samples.values())
    report["warnings"] = []
    report["train_complete"] = all(report["boxes_per_split"]["train"].values())
    for split in SPLITS:
        missing = [name for name, count in report["boxes_per_split"][split].items() if not count]
        if missing:
            message = f"Tập {split} thiếu lớp: {', '.join(missing)}."
            # SCB chỉ có sáu hành vi. Khi gộp thêm dữ liệu, kiểm tra đủ tám lớp.
            allowed_missing = {"using_phone", "looking_front"} if set(archives) == set(SCB) else set()
            if not counts[split] or (split == "train" and set(missing) - allowed_missing):
                raise ValueError(message + " Chưa thay dữ liệu hiện có.")
            report["warnings"].append(message)
    for split in SPLITS:
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True)
    with (folder / "sources.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["image", "split", "source", "original_file"])
        for digest, item in sorted(samples.items()):
            split = splits[digest]
            name = digest + PurePosixPath(item.path).suffix.lower()
            image = folder / "images" / split / name
            image.write_bytes(archives[item.source].read(item.path))
            label = folder / "labels" / split / (digest + ".txt")
            label.write_text("".join(" ".join(map(str, box)) + "\n" for box in sorted(item.boxes)), encoding="utf-8")
            for source, path in item.origins:
                writer.writerow([name, split, source, path])
    (folder / "merge_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def build(root, paths):
    ids = {c["name"]: c["id"] for c in behavior_catalog(root)}
    expected = {name for group in SUBSET_MAP.values() for name in group.values()} | {"using_phone", "looking_front"}
    if set(ids) != expected:
        raise ValueError("Cần cấu hình đúng 8 hành vi trong configs/data.yaml và configs/behaviors.yaml.")
    cfg = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    if cfg["path"] != "datasets/yolo" or any(cfg[s] != f"images/{s}" for s in SPLITS):
        raise ValueError("Cấu hình phải trỏ đến datasets/yolo/images/{train,val,test}.")
    target = root / "datasets/yolo"
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError("Đích datasets/yolo phải là thư mục thông thường.")
    target.parent.mkdir(parents=True, exist_ok=True)
    report = {"sources": {}}
    samples = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "yolo"
        with ExitStack() as stack:
            archives = {}
            for source in paths:
                print(f"Đang kiểm tra và gộp {source}…", flush=True)
                archives[source] = stack.enter_context(ZipFile(paths[source]))
                report["sources"][source] = collect(source, archives[source], ids, samples)
            write_dataset(folder, archives, samples, ids, report)
        backup = None
        if target.exists():
            backup = root / "datasets/raw/backups" / uuid.uuid4().hex
            backup.parent.mkdir(parents=True, exist_ok=True)
            target.rename(backup)
            print(f"Đã giữ bản trước tại {backup}")
        try:
            folder.rename(target)
        except BaseException:
            if backup is not None and not target.exists():
                backup.rename(target)
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description="Tải SCB từ Hugging Face và gộp ZIP YOLO cục bộ nếu có.")
    parser.add_argument("--extra-zip", type=Path, action="append", default=[], metavar="FILE",
                        help="ZIP YOLO bổ sung có data.yaml. Có thể dùng nhiều lần.")
    args = parser.parse_args()
    try:
        report = build(ROOT, sources(ROOT, args.extra_zip))
    except (OSError, HTTPException, BadZipFile, ValueError, KeyError, yaml.YAMLError, EOFError) as exc:
        raise SystemExit(f"Không thể chuẩn bị dữ liệu. {exc}") from None
    print(json.dumps(report["boxes_per_split"], indent=2, ensure_ascii=False))
    for warning in report["warnings"]:
        print(warning)
    if report["train_complete"]:
        print("Tập train có đủ 8 lớp.")
    else:
        print("SCB có 6 lớp. Dùng --extra-zip để bổ sung Dùng điện thoại và Nhìn bảng.")
    print("Xem datasets/yolo/merge_report.json và sources.csv.")
    print("Chạy python src/web_app.py để rà soát Ngủ gật và Nhìn bảng trước khi train.")


if __name__ == "__main__":
    main()
