"""Gộp SCB-Dataset (3 bộ đã giải nén) thành một dataset YOLO theo taxonomy của dự án.

Đầu vào : datasets/raw/scb_hf/extracted/**/{images,labels}/{train,val}
Đầu ra  : datasets/yolo/{images,labels}/{train,val,test}
          outputs/situations.csv   (tình huống/hành vi của từng ảnh)
          outputs/situation_stats.json

Các việc chính:
  1. Ánh xạ nhãn gốc của từng bộ sang lớp trong configs/data.yaml.
  2. Gộp ảnh trùng (cùng nội dung ở nhiều bộ): nhãn được hợp lại, vì mỗi bộ chỉ gán một nhóm hành vi.
  3. Chia lại train/val/test theo ảnh duy nhất để tránh rò rỉ dữ liệu giữa các split gốc.

Ví dụ:
    python scripts/build_scb_dataset.py
"""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/raw/scb_hf/extracted"
OUT = ROOT / "datasets/yolo"
REPORT = ROOT / "outputs"

# Lớp đích (khớp configs/data.yaml)
TARGET = {
    0: "raising_hand",
    1: "writing",
    2: "reading",
    3: "using_phone",
    4: "sleeping",
    5: "talking",
    6: "looking_front",
    7: "turning_head",
}

# Ánh xạ theo tên thư mục con của từng bộ: {class_id_gốc: class_id_đích}
# None = bỏ qua lớp đó.
SUBSET_MAP = {
    "SCB5-Handrise-Read-write-2024-9-17": {
        0: 0,     # hand-raising -> raising_hand
        1: 2,     # read -> reading
        2: 1,     # write -> writing
    },
    "SCB5-Turn-Bow-Head-2024-9-17": {
        0: 4,     # BowHead -> sleeping (cúi đầu, gần với ngủ gật; cần kiểm tra lại bằng mắt)
        1: 7,     # TurnHead -> turning_head (quay đầu)
    },
    "SCB5-Discuss-2024-9-17": {
        0: 5,     # discuss -> talking
    },
}


SHORT = {
    "SCB5-Handrise-Read-write-2024-9-17": "handrise",
    "SCB5-Turn-Bow-Head-2024-9-17": "bowhead",
    "SCB5-Discuss-2024-9-17": "discuss",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BAD_BOXES: list[str] = []


def read_labels(label_path: Path, mapping: dict) -> list[str]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        dst = mapping.get(int(parts[0]))
        if dst is None:
            continue
        # Bỏ box lỗi (tọa độ tâm/kích thước ngoài [0, 1]) - có 2 box như vậy trong dữ liệu gốc
        if not all(0.0 <= float(x) <= 1.0 for x in parts[1:]):
            BAD_BOXES.append(str(label_path))
            continue
        out.append(" ".join([str(dst), *parts[1:]]))
    return out


def main():
    # 1) Thu thập mọi ảnh, nhóm theo hash nội dung
    groups = defaultdict(lambda: {"src": None, "lines": set(), "subsets": set()})
    for subset, mapping in SUBSET_MAP.items():
        # Thư mục bộ con có thể nằm trong bộ lớn hơn (vd SCB_BowTurnHead_20250509/...)
        base = next(p for p in SRC.rglob(subset) if p.is_dir())
        for img in sorted(base.rglob("images/*/*.jpg")):
            split_dir = img.parent.name
            lbl = img.parent.parent.parent / "labels" / split_dir / f"{img.stem}.txt"
            h = md5(img)
            g = groups[h]
            g["src"] = g["src"] or img
            g["subsets"].add(subset)
            g["lines"].update(read_labels(lbl, mapping))

    # 2) Bỏ ảnh không có nhãn nào sau khi ánh xạ
    items = [(h, g) for h, g in groups.items() if g["lines"]]
    print(f"Ảnh duy nhất: {len(groups)} | có nhãn hợp lệ: {len(items)} | box lỗi đã bỏ: {len(BAD_BOXES)}")

    # 3) Chia train/val/test theo ảnh duy nhất (seed cố định)
    random.seed(42)
    random.shuffle(items)
    n = len(items)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    split_of = {}
    for i, (h, _) in enumerate(items):
        split_of[h] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    # 4) Ghi dataset YOLO
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    rows = []
    class_counts = Counter()
    split_counts = Counter()
    for h, g in items:
        split = split_of[h]
        name = g["src"].name
        shutil.copy2(g["src"], OUT / "images" / split / name)
        lines = sorted(g["lines"])
        (OUT / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")

        ids = [int(l.split()[0]) for l in lines]
        counts = Counter(ids)
        class_counts.update(counts)
        split_counts[split] += 1

        # 5) Phân loại tình huống của ảnh: hành vi chiếm đa số
        dominant = max(counts, key=counts.get)
        n_focus = sum(counts[i] for i in (0, 1, 2, 6))
        n_distract = sum(counts[i] for i in (3, 4, 5, 7))
        rows.append({
            "image": name,
            "split": split,
            "sources": "+".join(sorted(SHORT[s] for s in g["subsets"])),
            "num_boxes": len(ids),
            "dominant_behavior": TARGET[dominant],
            "focus_boxes": n_focus,
            "distract_boxes": n_distract,
            **{TARGET[i]: counts.get(i, 0) for i in TARGET},
        })

    # 6) Báo cáo
    REPORT.mkdir(parents=True, exist_ok=True)
    with open(REPORT / "situations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    stats = {
        "images_per_split": dict(split_counts),
        "boxes_per_class": {TARGET[i]: class_counts.get(i, 0) for i in TARGET},
        "dominant_situation_per_image": dict(Counter(r["dominant_behavior"] for r in rows)),
        "images_with_both_focus_and_distract": sum(
            1 for r in rows if r["focus_boxes"] and r["distract_boxes"]
        ),
    }
    (REPORT / "situation_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
