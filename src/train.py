import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from ultralytics import YOLO

from behavior_config import behavior_catalog

ROOT = Path(__file__).resolve().parents[1]


def resolve_data_yaml(src: Path) -> Path:
    """Ghi bản data.yaml với 'path' tuyệt đối, vì Ultralytics resolve đường dẫn tương đối theo cwd."""
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["path"] = str((ROOT / cfg.get("path", "datasets/yolo")).resolve())
    content = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()[:16]
    out = ROOT / "runs" / f"data_{digest}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        with NamedTemporaryFile(dir=out.parent, delete=False) as temp:
            temp.write(content)
        Path(temp.name).replace(out)
    return out


def write_test_report(validator):
    metrics = validator.metrics
    counts = getattr(metrics, "nt_per_class", None)
    if counts is None:  # Ultralytics 8.3 lưu số mẫu trên validator.
        counts = validator.nt_per_class
    measured = {cls: metrics.box.class_result(i) for i, cls in enumerate(metrics.box.ap_class_index)}
    path = validator.save_dir / "per_class.csv"
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["class_id", "class_name", "instances", "precision", "recall", "mAP50", "mAP50-95"])
        for cls, name in metrics.names.items():
            count = int(counts[cls])
            scores = measured.get(cls, (0.0,) * 4) if count else ("",) * 4
            writer.writerow([cls, name, count, *scores])
    print(f"Báo cáo tập test: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "configs/data.yaml"))
    ap.add_argument("--model", default="yolo11s.pt", help="yolo11n/s/m/l/x.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960, help="ảnh lớp học thường nhỏ/đông -> nên >= 960")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="'0' (GPU), 'cpu', ...")
    ap.add_argument("--name", default="behavior")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if Path(args.data).resolve() == ROOT / "configs/data.yaml":
        behavior_catalog(ROOT)
    data_yaml = resolve_data_yaml(Path(args.data))
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.name,
        patience=30,
        resume=args.resume,
        fliplr=0.5,
        mosaic=1.0,
        hsv_v=0.4,      # thay đổi độ sáng (đèn/ánh nắng)
        degrees=5.0,
        scale=0.5,
    )
    # Đánh giá cuối cùng trên tập test (chưa dùng khi chọn model)
    best = model.trainer.best
    print(f"Trọng số bàn giao: {best}")
    detector = YOLO(str(best))
    detector.add_callback("on_val_end", write_test_report)
    metrics = detector.val(data=str(data_yaml), split="test", project=str(model.trainer.save_dir),
                           name="test", device=args.device, imgsz=args.imgsz, batch=args.batch)
    print("mAP50-95:", metrics.box.map, "| mAP50:", metrics.box.map50)


if __name__ == "__main__":
    main()
