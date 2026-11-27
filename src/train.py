import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def resolve_data_yaml(src: Path) -> Path:
    """Ghi bản data.yaml với 'path' tuyệt đối, vì Ultralytics resolve đường dẫn tương đối theo cwd."""
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["path"] = str((ROOT / cfg.get("path", "datasets/yolo")).resolve())
    out = ROOT / "runs" / "data_resolved.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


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
    metrics = model.val(data=str(data_yaml), split="test")
    print("mAP50-95:", metrics.box.map, "| mAP50:", metrics.box.map50)


if __name__ == "__main__":
    main()
