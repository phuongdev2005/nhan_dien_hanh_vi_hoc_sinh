"""Chạy một phiên quan sát và lưu khung hình để giao diện tua lại."""
from __future__ import annotations

import base64
import csv
import json
import math
import shutil
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

from behavior_tracker import BehaviorSmoother, StudentLog
from predict import DEFAULT_FPS, infer_imgsz, is_image_source, load_config
from behavior_config import LEGACY_NAMES, behavior_catalog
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
    resolve_stage1_imgsz,
)

VALID_TRACKERS = ("bytetrack.yaml", "botsort.yaml")


class ModelCache:
    """Giữ sẵn trọng số YOLO đã nạp trên RAM/GPU để không mất 2–4 giây tải lại mỗi phiên."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, object]] = {}

    def get(self, path: Path):
        key = str(Path(path).resolve())
        mtime = Path(path).stat().st_mtime if Path(path).is_file() else 0.0
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached[0] == mtime:
                model = cached[1]
                # Xóa trạng thái tracker cũ của phiên trước nhưng giữ nguyên trọng số đã nạp.
                if getattr(model, "predictor", None) is not None:
                    model.predictor = None
                return model
        model = YOLO(str(path))
        new_mtime = Path(path).stat().st_mtime if Path(path).is_file() else mtime
        with self._lock:
            self._entries[key] = (new_mtime, model)
        return model

    def get_stage1(self, pose_weights: Path | None, person_weights: Path | None = None):
        if pose_weights is not None:
            try:
                model = self.get(pose_weights)
                if getattr(model, "task", None) == "pose" or model.names.get(0) == "person":
                    return model, getattr(model, "task", None) == "pose"
            except Exception:
                pass
        if person_weights is not None and Path(person_weights).is_file():
            model = self.get(person_weights)
            if model.names.get(0) == "person":
                return model, getattr(model, "task", None) == "pose"
        return None, False


class LatestFrameReader:
    """Luồng đọc camera trực tiếp (24+ FPS), luôn ghi đè khung mới nhất và bỏ frame tồn đọng."""

    def __init__(self, cap):
        self.cap = cap
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._ended = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            now = time.monotonic()
            with self._cond:
                if not ok:
                    self._ended = True
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._ts = now
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == last_seq and not self._ended and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None, 0.0, last_seq
                self._cond.wait(remaining)
            if self._seq == last_seq:
                return False, None, 0.0, last_seq
            return True, self._frame, self._ts, self._seq

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self.cap.release()


def cleanup_sessions(root: Path, keep: int = 10, active_id: str | None = None) -> int:
    """Xóa bớt các phiên cũ trong outputs/sessions để tránh đầy ổ đĩa."""
    if keep < 0 or not root.is_dir():
        return 0
    folders = [p for p in root.iterdir() if p.is_dir() and p.name != active_id]
    folders.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for old in folders[keep:]:
        try:
            shutil.rmtree(old)
            removed += 1
        except OSError:
            pass
    return removed


def open_capture(source):
    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    return cv2.VideoCapture(source)


def jpeg(frame, max_width: int = 960, quality: int = 78):
    height, width = frame.shape[:2]
    if width > max_width:
        frame = cv2.resize(frame, (max_width, round(height * max_width / width)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Không thể lưu khung hình.")
    return data.tobytes()


def load_image_bgr(path: Path):
    """Đọc ảnh tĩnh có tự xoay theo EXIF và hỗ trợ đường dẫn Unicode."""
    try:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError("Không đọc được ảnh. Kiểm tra lại tệp ảnh hợp lệ (JPG, PNG, BMP, WEBP, TIF).") from exc


class Observation:
    def __init__(self, root, name):
        self.id = uuid4().hex
        self.folder = root / self.id
        self.folder.mkdir(parents=True)
        self.stop = threading.Event()
        self.status = {"id": self.id, "name": name, "phase": "starting", "time": 0,
                       "total": None, "frame": None, "error": ""}
        self.db = self.folder / "preview.sqlite"
        with sqlite3.connect(self.db) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE samples (frame INTEGER PRIMARY KEY, t REAL, counts TEXT, boxes TEXT, jpg BLOB)")

    def run(self, weights, source, uploaded, trial=False, *,
            conf=0.30, distracted_conf=0.20, imgsz=None, agnostic_nms=True,
            tracker="bytetrack.yaml", device=None, sample_interval=0.25,
            pose_weights=None, person_weights=None, person_conf=0.20,
            window_sec=0.8, target_fps=8.0, model_cache=None, is_image=False):
        cap = None
        live_reader = None
        image_input = bool(is_image or (uploaded and is_image_source(str(source))))
        try:
            single_frame = None
            if image_input:
                single_frame = load_image_bgr(Path(source))
                fps = DEFAULT_FPS
                frames = 1
                total = None
            else:
                cap = open_capture(source)
                if not cap.isOpened():
                    raise ValueError("Không mở được nguồn. Kiểm tra tệp hoặc kết nối camera.")
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    fps = DEFAULT_FPS
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if uploaded else 0
                total = frames / fps if frames > 0 else None
            if trial or model_cache is None:
                model = YOLO(str(weights))
            else:
                model = model_cache.get(Path(weights))
            if trial:
                expected = {c["id"]: c["name"] for c in behavior_catalog()}
                if model.task != "detect" or model.names not in (expected, LEGACY_NAMES):
                    raise ValueError("Mô hình cần dùng tác vụ detect và đúng ID hành vi trong configs/data.yaml hoặc cấu hình ba lớp cũ.")
            focused, distracted, _ = load_config()
            states = list(model.names.values())
            state_set = set(states)
            has_focus_groups = bool(focused.intersection(states) and distracted.intersection(states))
            if not (state_set & (focused | distracted)):
                raise ValueError("Mô hình đã chọn chưa có nhãn hành vi lớp học.")
            if model_cache is not None:
                stage1_model, has_pose = model_cache.get_stage1(pose_weights, person_weights)
            else:
                stage1_model, has_pose = load_stage1_model(YOLO, pose_weights, person_weights)
            pose_analyzer = PoseBehaviorAnalyzer() if has_pose else None
            effective_imgsz = imgsz if imgsz else infer_imgsz(model, fallback=800)
            effective_device = auto_device(device)
            stage1_imgsz = resolve_stage1_imgsz(effective_imgsz, imgsz, effective_device, is_image=image_input)
            device_kw = {"device": effective_device}
            min_conf = min(conf, distracted_conf)
            fallback_state = "looking_front" if "looking_front" in state_set else None
            stride = 1 if image_input else (compute_stride(fps, target_fps) if uploaded else 1)
            step_gap = max(0.05, float(sample_interval) - 0.001)
            log = StudentLog(fps, focused, distracted)
            smoother = BehaviorSmoother(
                max(1, round((fps / stride) * window_sec)),
                distracted=distracted,
                distracted_boost=1.6,
                window_sec=window_sec,
            )
            self.status = dict(self.status, phase="running", total=total, states=states,
                               has_focus_groups=has_focus_groups, is_image=image_input,
                               settings={
                                   "conf": conf,
                                   "distracted_conf": distracted_conf,
                                   "imgsz": effective_imgsz,
                                   "stage1_imgsz": stage1_imgsz,
                                   "device": effective_device,
                                   "agnostic_nms": agnostic_nms,
                                   "tracker": tracker,
                                   "person_tracker": stage1_model is not None,
                                   "pose_enabled": has_pose,
                                   "window_sec": window_sec,
                                   "target_fps": target_fps,
                                   "stride": stride,
                               })
            if image_input:
                if stage1_model is not None:
                    p_res = stage1_model.predict(
                        single_frame, classes=[0], conf=person_conf,
                        imgsz=stage1_imgsz, verbose=False, **device_kw
                    )[0]
                    raw_persons = [
                        (float(b.conf.item()), *b.xyxyn[0].tolist(), idx)
                        for idx, b in enumerate(p_res.boxes)
                    ]
                    raw_persons.sort(key=lambda item: (item[1], item[2]))
                    kpts_all = extract_keypoints(p_res) if pose_analyzer is not None else None
                    persons = [(None, p[0], p[1], p[2], p[3], p[4]) for p in raw_persons]
                    kpts_ordered = [kpts_all[p[5]] for p in raw_persons] if kpts_all is not None else None
                    persons, kpts_ordered = dedupe_persons(persons, kpts_ordered)
                    persons = [(i + 1, *p[1:]) for i, p in enumerate(persons)]
                    pose_signals = (
                        pose_analyzer.analyze_frame(persons, kpts_ordered, 0.0, 0.0)
                        if pose_analyzer is not None else None
                    )
                    b_res = model.predict(
                        single_frame, conf=min_conf, imgsz=effective_imgsz,
                        agnostic_nms=False, verbose=False, **device_kw
                    )[0]
                    raw_behaviors = [
                        (model.names[int(b.cls.item())], float(b.conf.item()), *b.xyxyn[0].tolist())
                        for b in b_res.boxes
                    ]
                    behaviors = filter_behavior_boxes(raw_behaviors, distracted, conf, distracted_conf)
                    detections = match_behaviors_to_persons(
                        persons, behaviors, distracted,
                        pose_signals=pose_signals,
                        allowed_states=state_set,
                        fallback_state=fallback_state,
                        fallback_weight=0.22,
                        include_unmatched_conf=conf,
                    )
                else:
                    res = model.predict(
                        single_frame, conf=min_conf, imgsz=effective_imgsz,
                        agnostic_nms=False, verbose=False, **device_kw
                    )[0]
                    detections = []
                    for b in res.boxes:
                        st = model.names[int(b.cls.item())]
                        bc = float(b.conf.item())
                        thresh = distracted_conf if st in distracted else conf
                        if bc < thresh:
                            continue
                        detections.append((None, st, bc, *b.xyxyn[0].tolist()))
                    if agnostic_nms:
                        detections = dedupe_prioritize_distracted(detections, distracted)
                    detections.sort(key=lambda item: (item[3], item[4]))

                next_id = max((d[0] for d in detections if d[0] is not None), default=0) + 1
                boxes, counts = [], Counter()
                for tid, state, _, x1, y1, x2, y2 in detections:
                    if tid is None:
                        tid = next_id
                        next_id += 1
                    log.add(tid, 0, state, 1.0)
                    counts[state] += 1
                    boxes.append([tid, state, x1, y1, x2, y2])
                nf = sum(counts[s] for s in focused)
                nd = sum(counts[s] for s in distracted)
                with sqlite3.connect(self.db) as con, (self.folder / "frames.csv").open("w", newline="", encoding="utf-8-sig") as out:
                    con.execute("PRAGMA synchronous=NORMAL")
                    writer = csv.writer(out)
                    writer.writerow(["frame", "time_s", "n_students", *states, "focus_ratio"])
                    writer.writerow([0, 0.0, len(boxes), *[counts[s] for s in states],
                                     round(nf / (nf + nd), 3) if has_focus_groups and nf + nd else ""])
                    con.execute("INSERT INTO samples VALUES (?,?,?,?,?)",
                                (0, 0.0, json.dumps(counts), json.dumps(boxes),
                                 jpeg(single_frame, max_width=1440, quality=88)))
                    con.commit()
                self.status = dict(self.status, frame=0, time=0.0)
                previous_t = 0.0
            else:
                if not uploaded:
                    live_reader = LatestFrameReader(cap)
                index = 0
                processed = 0
                last_sample = -1.0
                started = None
                previous_t = 0.0
                last_seq = 0
                with sqlite3.connect(self.db) as con, (self.folder / "frames.csv").open("w", newline="", encoding="utf-8-sig") as out:
                    con.execute("PRAGMA synchronous=NORMAL")
                    writer = csv.writer(out)
                    writer.writerow(["frame", "time_s", "n_students", *states, "focus_ratio"])
                    while not self.stop.is_set():
                        if uploaded:
                            ok, frame = cap.read()
                            if not ok:
                                if not processed:
                                    raise ValueError("Không đọc được khung hình. Kiểm tra lại nguồn video.")
                                break
                            frame_index = index
                            t = frame_index / fps
                            dt = (stride / fps) if not processed else max(1.0 / fps, t - previous_t)
                            is_last = bool(frames and frame_index + 1 >= frames)
                            # Nhảy bước nhanh bằng cap.grab() (không giải mã RGB các frame trung gian).
                            skipped = 0
                            while skipped < stride - 1 and not is_last:
                                if not cap.grab():
                                    is_last = True
                                    break
                                skipped += 1
                            index += 1 + skipped
                        else:
                            ok, frame, now, last_seq = live_reader.read(last_seq, timeout=1.0)
                            if self.stop.is_set():
                                break
                            if not ok:
                                if not processed:
                                    raise ValueError("Không đọc được khung hình. Kiểm tra lại nguồn video.")
                                break
                            if started is None:
                                started = now
                            frame_index = processed
                            t = now - started
                            dt = (1.0 / fps) if not processed else max(0.0, t - previous_t)
                            is_last = False

                        previous_t = t
                        if stage1_model is not None:
                            p_res = stage1_model.track(
                                frame, persist=True, tracker=tracker, classes=[0],
                                conf=person_conf, imgsz=stage1_imgsz, verbose=False, **device_kw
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
                                pose_analyzer.analyze_frame(persons, kpts_frame, dt, t)
                                if pose_analyzer is not None else None
                            )
                            b_res = model.predict(
                                frame, conf=min_conf, imgsz=effective_imgsz,
                                agnostic_nms=False, verbose=False, **device_kw
                            )[0]
                            raw_behaviors = [
                                (model.names[int(b.cls.item())], float(b.conf.item()), *b.xyxyn[0].tolist())
                                for b in b_res.boxes
                            ]
                            behaviors = filter_behavior_boxes(raw_behaviors, distracted, conf, distracted_conf)
                            detections = match_behaviors_to_persons(
                                persons, behaviors, distracted,
                                pose_signals=pose_signals,
                                allowed_states=state_set,
                                fallback_state=fallback_state,
                                fallback_weight=0.22,
                                include_unmatched_conf=conf,
                            )
                        else:
                            res = model.track(
                                frame, persist=True, tracker=tracker, conf=min_conf,
                                imgsz=effective_imgsz, agnostic_nms=False, verbose=False, **device_kw
                            )[0]
                            detections = []
                            for b in res.boxes:
                                st = model.names[int(b.cls.item())]
                                bc = float(b.conf.item())
                                thresh = distracted_conf if st in distracted else conf
                                if bc < thresh:
                                    continue
                                tid = int(b.id.item()) if b.id is not None else None
                                detections.append((tid, st, bc, *b.xyxyn[0].tolist()))
                            if agnostic_nms:
                                detections = dedupe_prioritize_distracted(detections, distracted)

                        boxes, counts = [], Counter()
                        for tid, state, weight_conf, x1, y1, x2, y2 in detections:
                            if tid is not None:
                                state = smoother.update(tid, state, weight_conf, timestamp=t)
                                log.add(tid, round(t * fps), state, dt)
                            counts[state] += 1
                            boxes.append([tid, state, x1, y1, x2, y2])
                        nf = sum(counts[s] for s in focused)
                        nd = sum(counts[s] for s in distracted)
                        writer.writerow([frame_index, round(t, 3), len(boxes), *[counts[s] for s in states],
                                         round(nf / (nf + nd), 3) if has_focus_groups and nf + nd else ""])
                        if t - last_sample >= step_gap or is_last:
                            con.execute("INSERT INTO samples VALUES (?,?,?,?,?)",
                                        (frame_index, t, json.dumps(counts), json.dumps(boxes), jpeg(frame)))
                            con.commit()
                            self.status = dict(self.status, frame=frame_index, time=t)
                            last_sample = t
                        processed += 1
            rows = log.rows(fps, states)
            keys = ["track_id", "first_time_s", "last_time_s", "visible_s", "focus_ratio",
                    *[s + "_s" for s in states]]
            with (self.folder / "students.csv").open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.DictWriter(out, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            self.status = dict(self.status, phase="stopped" if self.stop.is_set() else "done",
                               time=previous_t)
        except Exception as exc:
            # Avoid exposing RTSP credentials or internal paths in a browser message.
            message = str(exc) if isinstance(exc, ValueError) and str(exc).startswith(("Không ", "Mô hình ")) else "Không thể phân tích nguồn. Kiểm tra trọng số và các thư viện trong requirements.txt."
            self.status = dict(self.status, phase="error", error=message)
        finally:
            if live_reader is not None:
                live_reader.close()
            elif cap is not None:
                cap.release()
            if uploaded:
                Path(source).unlink(missing_ok=True)
            if trial:
                Path(weights).unlink(missing_ok=True)

    def sample(self, index):
        with sqlite3.connect(self.db) as con:
            row = con.execute("SELECT t,counts,boxes,jpg FROM samples WHERE frame=?", (index,)).fetchone()
        if row is None:
            raise ValueError("Chưa có khung hình ở thời điểm này.")
        return {"time": row[0], "counts": json.loads(row[1]), "boxes": json.loads(row[2]),
                "image": "data:image/jpeg;base64," + base64.b64encode(row[3]).decode()}

    def review(self):
        with sqlite3.connect(self.db) as con:
            points = [[i, round(t, 3), json.loads(c)] for i,t,c in
                      con.execute("SELECT frame,t,counts FROM samples ORDER BY frame")]
        students = self.folder / "students.csv"
        with students.open(encoding="utf-8-sig") as inp:
            rows = list(csv.DictReader(inp))
        return {"points": points, "students": rows}
