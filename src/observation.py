"""Chạy một phiên quan sát và lưu khung hình để giao diện tua lại."""
import base64
import csv
import json
import math
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import cv2
from ultralytics import YOLO

from behavior_tracker import BehaviorSmoother, StudentLog
from predict import DEFAULT_FPS, load_config
from behavior_config import LEGACY_NAMES, behavior_catalog


def open_capture(source):
    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    return cv2.VideoCapture(source)


def jpeg(frame):
    height, width = frame.shape[:2]
    if width > 960:
        frame = cv2.resize(frame, (960, round(height * 960 / width)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise ValueError("Không thể lưu khung hình.")
    return data.tobytes()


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
            con.execute("CREATE TABLE samples (frame INTEGER PRIMARY KEY, t REAL, counts TEXT, boxes TEXT, jpg BLOB)")

    def run(self, weights, source, uploaded, trial=False):
        cap = None
        try:
            cap = open_capture(source)
            if not cap.isOpened():
                raise ValueError("Không mở được nguồn. Kiểm tra tệp hoặc kết nối camera.")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = DEFAULT_FPS
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if uploaded else 0
            total = frames / fps if frames > 0 else None
            model = YOLO(str(weights))
            if trial:
                expected = {c["id"]: c["name"] for c in behavior_catalog()}
                if model.task != "detect" or model.names not in (expected, LEGACY_NAMES):
                    raise ValueError("Mô hình cần dùng tác vụ detect và đúng ID hành vi trong configs/data.yaml hoặc cấu hình ba lớp cũ.")
            focused, distracted, _ = load_config()
            states = list(model.names.values())
            has_focus_groups = bool(focused.intersection(states) and distracted.intersection(states))
            if not (set(states) & (focused | distracted)):
                raise ValueError("Mô hình đã chọn chưa có nhãn hành vi lớp học.")
            log = StudentLog(fps, focused, distracted)
            smoother = BehaviorSmoother(round(fps * 2))
            self.status = dict(self.status, phase="running", total=total, states=states,
                               has_focus_groups=has_focus_groups)
            index = 0
            last_sample = -1
            started = None
            previous = 0
            with sqlite3.connect(self.db) as con, (self.folder / "frames.csv").open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.writer(out)
                writer.writerow(["frame", "time_s", "n_students", *states, "focus_ratio"])
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        if not index or not uploaded:
                            raise ValueError("Không đọc được khung hình. Kiểm tra lại nguồn video.")
                        break
                    now = time.monotonic()
                    if started is None:
                        started = now
                    t = index / fps if uploaded else now - started
                    dt = 1 / fps if uploaded or not index else t - previous
                    previous = t
                    res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                      conf=0.4, imgsz=960, verbose=False)[0]
                    boxes, counts = [], Counter()
                    for box in res.boxes:
                        state = model.names[int(box.cls.item())]
                        tid = int(box.id.item()) if box.id is not None else None
                        if tid is not None:
                            state = smoother.update(tid, state, float(box.conf.item()))
                            log.add(tid, round(t * fps), state, dt)
                        counts[state] += 1
                        boxes.append([tid, state, *box.xyxyn[0].tolist()])
                    nf = sum(counts[s] for s in focused)
                    nd = sum(counts[s] for s in distracted)
                    writer.writerow([index, round(t, 3), len(boxes), *[counts[s] for s in states],
                                     round(nf / (nf + nd), 3) if has_focus_groups and nf + nd else ""])
                    if t - last_sample >= 0.249 or (frames and index + 1 >= frames):
                        con.execute("INSERT INTO samples VALUES (?,?,?,?,?)",
                                    (index, t, json.dumps(counts), json.dumps(boxes), jpeg(frame)))
                        con.commit()
                        self.status = dict(self.status, frame=index, time=t)
                        last_sample = t
                    index += 1
            rows = log.rows(fps, states)
            keys = ["track_id", "first_time_s", "last_time_s", "visible_s", "focus_ratio",
                    *[s + "_s" for s in states]]
            with (self.folder / "students.csv").open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.DictWriter(out, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            self.status = dict(self.status, phase="stopped" if self.stop.is_set() else "done",
                               time=previous)
        except Exception as exc:
            # Avoid exposing RTSP credentials or internal paths in a browser message.
            message = str(exc) if isinstance(exc, ValueError) and str(exc).startswith(("Không ", "Mô hình ")) else "Không thể phân tích nguồn. Kiểm tra trọng số và các thư viện trong requirements.txt."
            self.status = dict(self.status, phase="error", error=message)
        finally:
            if cap is not None:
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
