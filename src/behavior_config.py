"""Quy ước hành vi của ứng dụng và thứ tự ID dùng cho YOLO."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGACY_NAMES = {0: "raising_hand", 1: "writing", 2: "reading"}


def load_config(root=ROOT):
    cfg = yaml.safe_load((root / "configs/behaviors.yaml").read_text(encoding="utf-8"))
    focused, distracted = set(cfg["focused"]), set(cfg["distracted"])
    labels = cfg["labels_vi"]
    if focused & distracted or focused | distracted != set(labels):
        raise ValueError("Mỗi hành vi trong labels_vi phải thuộc đúng một nhóm focused hoặc distracted.")
    return focused, distracted, labels


def behavior_catalog(root=ROOT):
    focused, _, labels = load_config(root)
    cfg = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    if (not isinstance(names, dict) or set(names) != set(range(len(labels)))
            or set(names.values()) != set(labels)):
        raise ValueError("ID trong data.yaml phải liên tiếp từ 0 và khớp các hành vi trong behaviors.yaml.")
    return [{"id": i, "name": names[i], "label": labels[names[i]],
             "group": "focused" if names[i] in focused else "distracted"} for i in range(len(names))]
