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
import math
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

from behavior_config import ROOT, load_config
from behavior_tracker import BehaviorSmoother, StudentLog
from two_stage import (
    PoseBehaviorAnalyzer,
    auto_device,
    compute_stride,
    dedupe_persons,
    dedupe_prioritize_distracted,
    extract_keypoints,
    filter_behavior_boxes,
    load_stage1_model,
    match_behaviors_to_persons,
    resolve_person_weights,
    resolve_pose_weights,
    resolve_stage1_imgsz,
)

DEFAULT_FPS = 25.0  # dùng cho webcam/RTSP khi không đọc được FPS
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def infer_imgsz(model, fallback: int = 800) -> int:
    """Đọc imgsz đã dùng khi huấn luyện từ checkpoint nếu có."""
    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        train_args = ckpt.get("train_args")
        if isinstance(train_args, dict):
            size = train_args.get("imgsz")
            if isinstance(size, int) and 320 <= size <= 1920:
                return size
    return fallback


def is_image_source(source) -> bool:
    return isinstance(source, str) and Path(source).is_file() and Path(source).suffix.lower() in IMAGE_EXTS


def source_fps(source) -> float:
    """Đọc FPS từ file video; ảnh tĩnh và webcam/RTSP dùng giá trị mặc định."""
    if isinstance(source, str) and Path(source).is_file() and not is_image_source(source):
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if math.isfinite(fps) and fps > 0:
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
    ap.add_argument("--pose-weights", type=Path, default=None,
                    help="trọng số YOLO-Pose cho tầng 1 (mặc định tự dùng/tải yolo11n-pose.pt)")
    ap.add_argument("--person-weights", type=Path, default=None,
                    help="trọng số YOLO person dự phòng khi chạy offline (mặc định tự tìm yolo11n.pt)")
    ap.add_argument("--person-tracker", action=argparse.BooleanOptionalAction, default=True,
                    help="bật chế độ 2 tầng: YOLO-Pose bắt đủ học sinh + khớp xương + best.pt")
    ap.add_argument("--conf", type=float, default=0.30, help="ngưỡng tin cậy nhóm tập trung")
    ap.add_argument("--distracted-conf", type=float, default=0.20, help="ngưỡng tin cậy nhóm mất tập trung")
    ap.add_argument("--person-conf", type=float, default=0.20, help="ngưỡng tin cậy tầng 1 (person)")
    ap.add_argument("--imgsz", type=int, default=0,
                    help="kích thước ảnh suy luận (0 = tự lấy theo mô hình, mặc định fallback 800)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml hoặc botsort.yaml")
    ap.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True,
                    help="gộp khung trùng nhau giữa các lớp trên cùng một học sinh")
    ap.add_argument("--window-sec", type=float, default=0.8,
                    help="cửa sổ làm mượt (giây); nhỏ hơn thì phản ứng nhanh hơn với hành vi ngắn")
    ap.add_argument("--target-fps", type=float, default=8.0,
                    help="tốc độ phân tích AI cho video (FPS; 0 = đủ mọi frame). Video xuất vẫn giữ FPS gốc")
    ap.add_argument("--show", action="store_true", help="hiển thị cửa sổ realtime")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    focused, distracted, labels_vi = load_config()
    effective_device = auto_device(args.device)
    model = YOLO(args.weights)
    effective_imgsz = args.imgsz if args.imgsz else infer_imgsz(model, fallback=800)
    names = model.names
    state_names = list(names.values())
    state_set = set(state_names)
    has_focus_groups = bool(focused.intersection(state_names) and distracted.intersection(state_names))
    fallback_state = "looking_front" if "looking_front" in state_set else None

    stage1_model, has_pose = (None, False)
    if args.person_tracker:
        pose_w = args.pose_weights if args.pose_weights is not None else resolve_pose_weights(ROOT)
        person_w = args.person_weights if args.person_weights is not None else resolve_person_weights(ROOT)
        stage1_model, has_pose = load_stage1_model(YOLO, pose_w, person_w)
    pose_analyzer = PoseBehaviorAnalyzer() if has_pose else None

    source = int(args.source) if args.source.isdigit() else args.source
    image_input = is_image_source(source)
    stage1_imgsz = resolve_stage1_imgsz(effective_imgsz, args.imgsz or None, effective_device, is_image=image_input)
    video_file = isinstance(source, str) and Path(source).is_file() and not image_input
    fps = source_fps(source)
    stride = compute_stride(fps, args.target_fps) if video_file else 1
    smoother = BehaviorSmoother(
        window=max(1, round((fps / stride) * args.window_sec)),
        distracted=distracted,
        distracted_boost=1.6,
        window_sec=args.window_sec,
    )
    log = StudentLog(fps, focused, distracted)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "webcam" if isinstance(source, int) else Path(str(source)).stem or "stream"
    frames_csv = out_dir / f"{stem}_frames.csv"
    students_csv = out_dir / f"{stem}_students.csv"

    writer = None
    totals_sec = Counter()  # tổng số giây x học sinh ở mỗi trạng thái đã làm mượt
    frame_idx = 0
    started = None
    previous_t = 0.0
    min_conf = min(args.conf, args.distracted_conf)

    def infer_frame(img, dt_step: float, now_t: float):
        if stage1_model is not None:
            if image_input:
                p_res = stage1_model.predict(
                    img, classes=[0], conf=args.person_conf,
                    imgsz=stage1_imgsz, device=effective_device, verbose=False,
                )[0]
                raw_persons = [
                    (float(b.conf.item()), *b.xyxyn[0].tolist(), idx)
                    for idx, b in enumerate(p_res.boxes)
                ]
                raw_persons.sort(key=lambda item: (item[1], item[2]))
                kpts_all = extract_keypoints(p_res) if pose_analyzer is not None else None
                persons = [(None, p[0], p[1], p[2], p[3], p[4]) for p in raw_persons]
                kpts_frame = [kpts_all[p[5]] for p in raw_persons] if kpts_all is not None else None
                persons, kpts_frame = dedupe_persons(persons, kpts_frame)
                persons = [(i + 1, *p[1:]) for i, p in enumerate(persons)]
            else:
                p_res = stage1_model.track(
                    img, persist=True, tracker=args.tracker, classes=[0],
                    conf=args.person_conf, imgsz=stage1_imgsz, device=effective_device, verbose=False,
                )[0]
                persons = [
                    (
                        int(b.id.item()) if b.id is not None else None,
                        float(b.conf.item()),
                        *b.xyxyn[0].tolist(),
                    )
                    for b in p_res.boxes
                ]
                kpts_frame = extract_keypoints(p_res) if pose_analyzer is not None else None
                persons, kpts_frame = dedupe_persons(persons, kpts_frame)
            pose_signals = (
                pose_analyzer.analyze_frame(persons, kpts_frame, 0.0 if image_input else dt_step, now_t)
                if pose_analyzer is not None else None
            )
            b_res = model.predict(
                img, conf=min_conf, imgsz=effective_imgsz,
                agnostic_nms=False, device=effective_device, verbose=False,
            )[0]
            raw_behaviors = [
                (names[int(b.cls.item())], float(b.conf.item()), *b.xyxyn[0].tolist())
                for b in b_res.boxes
            ]
            behaviors = filter_behavior_boxes(raw_behaviors, distracted, args.conf, args.distracted_conf)
            dets = match_behaviors_to_persons(
                persons, behaviors, distracted,
                pose_signals=pose_signals,
                allowed_states=state_set,
                fallback_state=fallback_state,
                fallback_weight=0.22,
                include_unmatched_conf=args.conf,
            )
        else:
            res = model.track(
                img, persist=True, tracker=args.tracker, conf=min_conf,
                imgsz=effective_imgsz, agnostic_nms=False, device=effective_device, verbose=False,
            )[0]
            dets = []
            for b in res.boxes:
                st = names[int(b.cls.item())]
                bc = float(b.conf.item())
                thresh = args.distracted_conf if st in distracted else args.conf
                if bc < thresh:
                    continue
                tid = int(b.id.item()) if b.id is not None else None
                dets.append((tid, st, bc, *b.xyxyn[0].tolist()))
            if args.agnostic_nms:
                dets = dedupe_prioritize_distracted(dets, distracted)

        smoothed = []
        for tid, state, weight_conf, nx1, ny1, nx2, ny2 in dets:
            if tid is not None:
                state = smoother.update(tid, state, weight_conf, timestamp=now_t)
                log.add(tid, round(now_t * fps), state, duration=dt_step)
            smoothed.append((tid, state, nx1, ny1, nx2, ny2))
        return smoothed

    def draw_and_record(img, smoothed_dets, t_val: float, dt_val: float, frame_w, record_totals: bool):
        h, w = img.shape[:2]
        frame_states = Counter()
        for tid, state, nx1, ny1, nx2, ny2 in smoothed_dets:
            frame_states[state] += 1
            x1, y1, x2, y2 = int(nx1 * w), int(ny1 * h), int(nx2 * w), int(ny2 * h)
            color = color_for(state, focused, distracted)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            tag = f"#{tid} " if tid is not None else ""
            cv2.putText(img, f"{tag}{state}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if record_totals:
            for k, v in frame_states.items():
                totals_sec[k] += v * dt_val
        n_f = sum(v for k, v in frame_states.items() if k in focused)
        n_d = sum(v for k, v in frame_states.items() if k in distracted)
        ratio = n_f / (n_f + n_d) if (n_f + n_d) else 0.0
        if record_totals:
            frame_w.writerow([frame_idx, round(t_val, 3), len(smoothed_dets),
                              *[frame_states.get(s, 0) for s in state_names],
                              round(ratio, 3) if has_focus_groups and n_f + n_d else ""])
        if has_focus_groups and n_f + n_d:
            cv2.putText(img, f"Tap trung: {ratio:.0%}  ({n_f} / {n_f + n_d} hoc sinh)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return img

    with open(frames_csv, "w", newline="", encoding="utf-8") as f:
        frame_w = csv.writer(f)
        frame_w.writerow(["frame", "time_s", "n_students", *state_names, "focus_ratio"])

        if image_input:
            img = cv2.imread(str(source))
            if img is None:
                raise SystemExit(f"Không đọc được ảnh: {source}")
            dets = infer_frame(img, 1.0 / fps, 0.0)
            annotated = draw_and_record(img.copy(), dets, 0.0, 1.0 / fps, frame_w, True)
            cv2.imwrite(str(out_dir / f"{stem}_out.jpg"), annotated)
            frame_idx = 1
            if args.show:
                cv2.imshow("Hanh vi hoc sinh", annotated)
                cv2.waitKey(0)
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise SystemExit(f"Không mở được nguồn: {source}")
            last_dets: list[tuple] = []
            try:
                while True:
                    ok, raw_frame = cap.read()
                    if not ok:
                        break
                    now = time.monotonic()
                    if started is None:
                        started = now
                    if video_file:
                        t = frame_idx / fps
                        run_ai = (frame_idx % stride == 0)
                        dt_ai = (stride / fps) if frame_idx == 0 else (t - previous_t)
                    else:
                        t = now - started
                        run_ai = True
                        dt_ai = (1.0 / fps) if frame_idx == 0 else max(0.0, t - previous_t)

                    if run_ai:
                        last_dets = infer_frame(raw_frame, dt_ai, t)
                        previous_t = t

                    annotated = draw_and_record(raw_frame.copy(), last_dets, t, dt_ai, frame_w, run_ai)
                    if writer is None and not isinstance(source, int):
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(out_dir / f"{stem}.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if writer:
                        writer.write(annotated)
                    if args.show:
                        cv2.imshow("Hanh vi hoc sinh", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    frame_idx += 1
            finally:
                cap.release()

    if writer:
        writer.release()
    cv2.destroyAllWindows()

    rows = log.rows(fps, state_names)
    with open(students_csv, "w", newline="", encoding="utf-8") as f:
        if rows:
            w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows)

    mode = "2 tầng (YOLO-Pose)" if has_pose else ("2 tầng (person)" if stage1_model is not None else "1 tầng")
    print(f"\nĐã xử lý {frame_idx} frame ({mode}, device={effective_device}, stride={stride}, imgsz={effective_imgsz}, conf={args.conf}/{args.distracted_conf}), theo dõi {len(rows)} học sinh.")
    print(f"Frame: {frames_csv}\nHọc sinh: {students_csv}")

    f_total = sum(v for k, v in totals_sec.items() if k in focused)
    d_total = sum(v for k, v in totals_sec.items() if k in distracted)
    if has_focus_groups and f_total + d_total:
        print(f"Tỉ lệ tập trung trung bình của lớp: {f_total / (f_total + d_total):.1%}")
    print("Thời gian theo trạng thái (số giây x học sinh):")
    for k, v in totals_sec.most_common():
        print(f"  {labels_vi.get(k, k)}: {v:.0f}s")

    ranked = sorted((r for r in rows if has_focus_groups and r["visible_s"] >= 10), key=lambda r: r["focus_ratio"])
    if ranked:
        print("Học sinh có tỉ lệ tập trung thấp nhất:")
        for r in ranked[:5]:
            print(f"  #{r['track_id']}: {r['focus_ratio']:.0%} ({r['visible_s']:.0f}s)")


if __name__ == "__main__":
    main()
