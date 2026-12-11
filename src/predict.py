"""Nhận diện và theo dõi hành vi từng học sinh trên video / webcam / RTSP.

Ví dụ:
    python src/predict.py --weights runs/behavior/weights/best.pt --source lop.mp4
    python src/predict.py --weights best.pt --source 0                 # webcam
    python src/predict.py --weights best.pt --source rtsp://... --show

Quy trình:
    1. YOLO phát hiện + gán ID cho từng học sinh (ByteTrack).
    2. Làm mượt hành vi của mỗi ID trên cửa sổ --window-sec giây (xem behavior_tracker.py).
    3. Cộng dồn số giây ở từng trạng thái cho mỗi học sinh.

Kết quả (trong thư mục --out):
    <tên>.mp4                video đã vẽ khung, ID và trạng thái đã làm mượt
    <tên>_frames.csv         số học sinh theo từng trạng thái, mỗi frame
    <tên>_students.csv       thời gian từng trạng thái, tỉ lệ tập trung của mỗi học sinh
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

from behavior_config import ROOT, load_config
from behavior_tracker import BehaviorSmoother, StudentLog

DEFAULT_FPS = 25.0  # dùng cho webcam/RTSP khi không đọc được FPS


def source_fps(source) -> float:
    """Đọc FPS từ file video; webcam/RTSP dùng giá trị mặc định."""
    if isinstance(source, str) and Path(source).is_file():
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        cap.release()
        return float(fps)
    return DEFAULT_FPS


def color_for(state: str, focused: set, distracted: set) -> tuple:
    if state in focused:
        return (0, 200, 0)
    if state in distracted:
        return (0, 0, 255)
    return (180, 180, 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="đường dẫn video/ảnh, số webcam, hoặc rtsp://")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml hoặc botsort.yaml")
    ap.add_argument("--window-sec", type=float, default=2.0,
                    help="cửa sổ làm mượt (giây); lớn hơn thì ổn định hơn nhưng phản ứng chậm")
    ap.add_argument("--show", action="store_true", help="hiển thị cửa sổ realtime")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    focused, distracted, labels_vi = load_config()
    model = YOLO(args.weights)
    names = model.names
    state_names = list(names.values())
    has_focus_groups = bool(focused.intersection(state_names) and distracted.intersection(state_names))

    source = int(args.source) if args.source.isdigit() else args.source
    fps = source_fps(source)
    smoother = BehaviorSmoother(window=round(args.window_sec * fps))
    log = StudentLog(fps, focused, distracted)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "webcam" if isinstance(source, int) else Path(str(source)).stem or "stream"
    frames_csv = out_dir / f"{stem}_frames.csv"
    students_csv = out_dir / f"{stem}_students.csv"

    writer = None
    totals = Counter()   # tổng số lần (frame x học sinh) ở mỗi trạng thái đã làm mượt
    frame_idx = 0
    t0 = time.time()

    with open(frames_csv, "w", newline="", encoding="utf-8") as f:
        frame_w = csv.writer(f)
        frame_w.writerow(["frame", "time_s", "n_students", *state_names, "focus_ratio"])

        results = model.track(source, stream=True, persist=True, tracker=args.tracker,
                              conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
        for res in results:
            frame = res.orig_img.copy()
            boxes = res.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            frame_states = Counter()

            for box, tid in zip(boxes, ids):
                cls = names[int(box.cls)]
                conf = float(box.conf)
                if tid is None:
                    state = cls  # chưa có ID: dùng nhãn thô, không làm mượt
                else:
                    state = smoother.update(tid, cls, conf)
                    log.add(tid, frame_idx, state)
                frame_states[state] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = color_for(state, focused, distracted)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                tag = f"#{tid} " if tid is not None else ""
                cv2.putText(frame, f"{tag}{state}", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            totals.update(frame_states)
            n_f = sum(v for k, v in frame_states.items() if k in focused)
            n_d = sum(v for k, v in frame_states.items() if k in distracted)
            ratio = n_f / (n_f + n_d) if (n_f + n_d) else 0.0
            frame_w.writerow([frame_idx, round(frame_idx / fps, 2), len(boxes),
                              *[frame_states.get(s, 0) for s in state_names], round(ratio, 3) if has_focus_groups and n_f + n_d else ""])

            if has_focus_groups and n_f + n_d:
                cv2.putText(frame, f"Tap trung: {ratio:.0%}  ({n_f} / {n_f + n_d} hoc sinh)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if writer is None and not isinstance(source, int):
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / f"{stem}.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if writer:
                writer.write(frame)
            if args.show:
                cv2.imshow("Hanh vi hoc sinh", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1

    if writer:
        writer.release()
    cv2.destroyAllWindows()

    rows = log.rows(fps, state_names)
    with open(students_csv, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\nĐã xử lý {frame_idx} frame, theo dõi {len(rows)} học sinh.")
    print(f"Frame: {frames_csv}\nHọc sinh: {students_csv}")

    f_total = sum(v for k, v in totals.items() if k in focused)
    d_total = sum(v for k, v in totals.items() if k in distracted)
    if has_focus_groups and f_total + d_total:
        print(f"Tỉ lệ tập trung trung bình của lớp: {f_total / (f_total + d_total):.1%}")
    print("Thời gian theo trạng thái (số giây x học sinh):")
    for k, v in totals.most_common():
        print(f"  {labels_vi.get(k, k)}: {v / fps:.0f}s")

    ranked = sorted((r for r in rows if has_focus_groups and r["visible_s"] >= 10), key=lambda r: r["focus_ratio"])
    if ranked:
        print("Học sinh có tỉ lệ tập trung thấp nhất:")
        for r in ranked[:5]:
            print(f"  #{r['track_id']}: {r['focus_ratio']:.0%} ({r['visible_s']:.0f}s)")


if __name__ == "__main__":
    main()
